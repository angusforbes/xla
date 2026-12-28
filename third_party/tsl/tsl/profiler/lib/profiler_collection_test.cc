/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "tsl/profiler/lib/profiler_collection.h"

#include <any>
#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "tsl/profiler/lib/profiler_controller.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/profiler_session.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/platform/test.h"

namespace tsl {
namespace profiler {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::tensorflow::profiler::XSpace;
using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;
using ::testing::UnorderedElementsAre;

std::vector<std::string> PlaneNames(const XSpace& space) {
  std::vector<std::string> names;
  names.reserve(space.planes_size());
  for (const auto& plane : space.planes()) {
    names.push_back(plane.name());
  }
  return names;
}

class NonStreamingProfiler : public ProfilerInterface {
 public:
  NonStreamingProfiler(absl::string_view plane_name,
                       std::atomic<int>* collect_calls,
                       absl::Status start_status = absl::OkStatus(),
                       absl::Status collect_status = absl::OkStatus(),
                       std::vector<std::string>* events = nullptr)
      : plane_name_(plane_name),
        collect_calls_(collect_calls),
        start_status_(std::move(start_status)),
        collect_status_(std::move(collect_status)),
        events_(events) {}

  absl::Status Start() override { return start_status_; }
  absl::Status Stop() override { return stop_status_; }
  void set_stop_status(absl::Status status) {
    stop_status_ = std::move(status);
  }

  absl::Status CollectData(XSpace* space) override {
    if (collect_calls_ != nullptr) {
      collect_calls_->fetch_add(1, std::memory_order_relaxed);
    }
    if (events_ != nullptr) {
      events_->push_back("collect");
    }
    if (!plane_name_.empty()) {
      space->add_planes()->set_name(plane_name_);
    }
    return collect_status_;
  }

 private:
  std::string plane_name_;
  std::atomic<int>* collect_calls_;
  absl::Status start_status_;
  absl::Status stop_status_;
  absl::Status collect_status_;
  std::vector<std::string>* events_;
};

class StreamingProfiler : public ProfilerInterface {
 public:
  StreamingProfiler(absl::string_view prefix, std::atomic<int>* collect_calls,
                    absl::Notification* first_consumed = nullptr,
                    int fail_on_call = 0,
                    absl::Status fail_status = absl::OkStatus(),
                    bool fail_serialize = false,
                    std::vector<std::string>* events = nullptr)
      : prefix_(prefix),
        collect_calls_(collect_calls),
        first_consumed_(first_consumed),
        fail_on_call_(fail_on_call),
        fail_status_(std::move(fail_status)),
        fail_serialize_(fail_serialize),
        events_(events) {}

  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override { return absl::OkStatus(); }

  absl::Status CollectData(XSpace* space) override {
    if (collect_calls_ != nullptr) {
      collect_calls_->fetch_add(1, std::memory_order_relaxed);
    }
    space->add_planes()->set_name(absl::StrCat(prefix_, "_collect"));
    return absl::OkStatus();
  }

  absl::StatusOr<ConsumeResult> Consume() override {
    const int seq = consume_calls_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == 1 && first_consumed_ != nullptr) {
      first_consumed_->Notify();
    }
    if (seq == 1 && !first_call_status_.ok()) {
      return first_call_status_;
    }
    if (seq == fail_on_call_) {
      return fail_status_;
    }
    return ConsumeResult{.data = std::any(seq), .estimated_size_bytes = 8};
  }

  absl::Status Serialize(std::any data, XSpace* space) override {
    if (fail_serialize_) {
      return absl::InternalError("serialize failed");
    }
    if (events_ != nullptr) {
      events_->push_back("serialize");
    }
    space->add_planes()->set_name(
        absl::StrCat(prefix_, "_", std::any_cast<int>(data)));
    return absl::OkStatus();
  }

  void set_first_call_status(absl::Status status) {
    first_call_status_ = std::move(status);
  }

 private:
  std::string prefix_;
  std::atomic<int>* collect_calls_;
  absl::Notification* first_consumed_;
  int fail_on_call_;
  absl::Status fail_status_;
  absl::Status first_call_status_;
  bool fail_serialize_;
  std::vector<std::string>* events_;
  std::atomic<int> consume_calls_{0};
};

TEST(ProfilerCollectionTest, SurfacesAllErrorsAndCollectsOnlyUnimplemented) {
  std::atomic<int> healthy_collects{0};
  std::atomic<int> failed_start_collects{0};
  std::atomic<int> failed_collect_calls{0};
  std::atomic<int> flaky_collects{0};

  std::vector<std::unique_ptr<ProfilerInterface>> children;
  children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<StreamingProfiler>("stream", &healthy_collects)));
  children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<NonStreamingProfiler>(
          "", &failed_start_collects, absl::InternalError("device busy"))));
  children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<NonStreamingProfiler>(
          "", &failed_collect_calls, absl::OkStatus(),
          absl::DataLossError("tail boom"))));
  children.push_back(
      std::make_unique<ProfilerController>(std::make_unique<StreamingProfiler>(
          "flaky", &flaky_collects, /*first_consumed=*/nullptr,
          /*fail_on_call=*/2, absl::InternalError("mid-run consume"))));

  ProfilerCollection collection(std::move(children));
  EXPECT_THAT(collection.Start(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("device busy")));

  XSpace space;
  for (int poll = 0; poll < 3; ++poll) {
    auto chunk = collection.Consume();
    ASSERT_THAT(chunk, IsOk());
    ASSERT_THAT(collection.Serialize(std::move(chunk->data), &space), IsOk());
  }
  EXPECT_THAT(collection.Stop(),
              StatusIs(absl::StatusCode::kAborted, HasSubstr("device busy")));

  collection.CollectNonStreamingData(&space);
  EXPECT_EQ(healthy_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failed_start_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failed_collect_calls.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(flaky_collects.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(PlaneNames(space),
              UnorderedElementsAre("stream_1", "stream_2", "stream_3",
                                   "flaky_1", "flaky_3"));
  EXPECT_THAT(
      space.errors(),
      UnorderedElementsAre(HasSubstr("device busy"), HasSubstr("tail boom"),
                           HasSubstr("mid-run consume")));
}

TEST(ProfilerCollectionTest, SkipsCollectAfterOkThenUnimplementedAndClears) {
  std::atomic<int> switched_collects{0};
  std::atomic<int> unimpl_then_fail_collects{0};
  std::atomic<int> meta_collects{0};
  auto unimpl_then_fail = std::make_unique<StreamingProfiler>(
      "utf", &unimpl_then_fail_collects, /*first_consumed=*/nullptr,
      /*fail_on_call=*/2, absl::InternalError("later real failure"));
  unimpl_then_fail->set_first_call_status(absl::UnimplementedError("not yet"));

  std::vector<std::unique_ptr<ProfilerInterface>> children;
  children.push_back(std::make_unique<StreamingProfiler>(
      "switched", &switched_collects, /*first_consumed=*/nullptr,
      /*fail_on_call=*/2, absl::UnimplementedError("switched later")));
  children.push_back(std::move(unimpl_then_fail));
  children.push_back(
      std::make_unique<NonStreamingProfiler>("meta", &meta_collects));

  ProfilerCollection collection(std::move(children));
  ASSERT_THAT(collection.Start(), IsOk());
  ASSERT_THAT(collection.Consume(), IsOk());
  ASSERT_THAT(collection.Consume(), IsOk());
  ASSERT_THAT(collection.Stop(), IsOk());

  XSpace space;
  collection.CollectNonStreamingData(&space);
  EXPECT_EQ(switched_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(unimpl_then_fail_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(meta_collects.load(std::memory_order_relaxed), 1);
  EXPECT_THAT(PlaneNames(space), ElementsAre("meta"));
  EXPECT_THAT(space.errors(),
              UnorderedElementsAre(HasSubstr("switched later"),
                                   HasSubstr("later real failure")));

  // CollectData() clears the collection, so a subsequent
  // CollectNonStreamingData() call is a no-op.
  EXPECT_THAT(collection.CollectData(&space), IsOk());
  collection.CollectNonStreamingData(&space);
  EXPECT_EQ(meta_collects.load(std::memory_order_relaxed), 2);
}

TEST(ProfilerCollectionTest, SkipsCollectAfterUnimplementedThenOk) {
  std::atomic<int> late_stream_collects{0};
  auto unimpl_then_ok =
      std::make_unique<StreamingProfiler>("late_stream", &late_stream_collects);
  unimpl_then_ok->set_first_call_status(
      absl::UnimplementedError("not ready yet"));

  std::vector<std::unique_ptr<ProfilerInterface>> children;
  children.push_back(std::move(unimpl_then_ok));
  ProfilerCollection collection(std::move(children));
  ASSERT_THAT(collection.Start(), IsOk());

  XSpace space;
  for (int poll = 0; poll < 2; ++poll) {
    auto chunk = collection.Consume();
    ASSERT_THAT(chunk, IsOk());
    ASSERT_THAT(collection.Serialize(std::move(chunk->data), &space), IsOk());
  }
  ASSERT_THAT(collection.Stop(), IsOk());

  collection.CollectNonStreamingData(&space);
  EXPECT_EQ(late_stream_collects.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(PlaneNames(space), ElementsAre("late_stream_2"));
  EXPECT_THAT(space.errors(), ElementsAre(HasSubstr("not ready yet")));
}

TEST(ProfilerCollectionTest,
     LogsAndRecordsFirstConsumeFailureOnceAcrossRepeatedPolls) {
  std::atomic<int> failing_collects{0};
  auto failing = std::make_unique<StreamingProfiler>(
      "failing", &failing_collects, /*first_consumed=*/nullptr,
      /*fail_on_call=*/2, absl::InternalError("second fail"));
  failing->set_first_call_status(absl::InternalError("first fail"));

  std::vector<std::unique_ptr<ProfilerInterface>> children;
  children.push_back(std::move(failing));
  ProfilerCollection collection(std::move(children));
  ASSERT_THAT(collection.Start(), IsOk());

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       AllOf(HasSubstr("Profiler consume failed:"),
                             HasSubstr("first fail"))))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       AllOf(HasSubstr("Profiler consume failed:"),
                             HasSubstr("second fail"))))
      .Times(0);
  log.StartCapturingLogs();

  ASSERT_THAT(collection.Consume(), IsOk());
  ASSERT_THAT(collection.Consume(), IsOk());
  ASSERT_THAT(collection.Stop(), IsOk());

  XSpace space;
  collection.CollectNonStreamingData(&space);
  EXPECT_EQ(failing_collects.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(space.errors(), ElementsAre(HasSubstr("first fail")));
}

#if !defined(IS_MOBILE_PLATFORM)
class ProfilerSessionSerializeChunksTest : public ::testing::Test {
 protected:
  void SetUp() override { ClearRegisteredProfilersForTest(); }
  void TearDown() override { ClearRegisteredProfilersForTest(); }

  static tensorflow::ProfileOptions ContinuousOptions() {
    tensorflow::ProfileOptions options = ProfilerSession::DefaultOptions();
    (*options.mutable_advanced_configuration())["enable_continuous_profiling"]
        .set_bool_value(true);
    return options;
  }
};

TEST_F(ProfilerSessionSerializeChunksTest,
       CollectsNonStreamingDataIntoLastChunkAfterSerialize) {
  std::atomic<int> streaming_collects{0};
  std::atomic<int> non_streaming_collects{0};
  absl::Notification first_consumed;
  std::vector<std::string> events;

  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>(
        "chunk", &streaming_collects, &first_consumed, /*fail_on_call=*/0,
        absl::OkStatus(), /*fail_serialize=*/false, &events);
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>(
        "meta", &non_streaming_collects, absl::OkStatus(), absl::OkStatus(),
        &events);
  });

  auto session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(session->Status(), IsOk());
  first_consumed.WaitForNotification();
  ASSERT_THAT(session->Stop(), IsOk());

  std::vector<XSpace> spaces = session->SerializeChunks();
  ASSERT_GE(spaces.size(), 2);
  EXPECT_EQ(streaming_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(non_streaming_collects.load(std::memory_order_relaxed), 1);
  for (size_t i = 0; i + 1 < spaces.size(); ++i) {
    EXPECT_THAT(PlaneNames(spaces[i]), Not(Contains("meta")));
  }
  EXPECT_THAT(PlaneNames(spaces.back()), Contains("meta"));
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back(), "collect");
}

TEST_F(ProfilerSessionSerializeChunksTest,
       SerializeChunksWithoutPriorStopCollectsNonStreamingData) {
  std::atomic<int> streaming_collects{0};
  std::atomic<int> non_streaming_collects{0};
  absl::Notification first_consumed;

  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>("chunk", &streaming_collects,
                                               &first_consumed);
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>("meta",
                                                  &non_streaming_collects);
  });

  auto session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(session->Status(), IsOk());
  first_consumed.WaitForNotification();

  std::vector<XSpace> spaces = session->SerializeChunks();
  ASSERT_FALSE(spaces.empty());
  EXPECT_EQ(streaming_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(non_streaming_collects.load(std::memory_order_relaxed), 1);
  EXPECT_THAT(PlaneNames(spaces.back()), Contains("meta"));
}

TEST_F(ProfilerSessionSerializeChunksTest,
       SurfacesStartStopCollectAndConsumeErrorsInLastChunk) {
  std::atomic<int> streaming_collects{0};
  std::atomic<int> failed_start_collects{0};
  std::atomic<int> failed_stop_collects{0};
  std::atomic<int> failing_tail_collects{0};
  std::atomic<int> flaky_collects{0};
  absl::Notification first_consumed;

  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>("chunk", &streaming_collects);
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>(
        "", &failed_start_collects, absl::InternalError("device busy"));
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    auto failing_stop =
        std::make_unique<NonStreamingProfiler>("", &failed_stop_collects);
    failing_stop->set_stop_status(absl::InternalError("stop boom"));
    return failing_stop;
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>(
        "", &failing_tail_collects, absl::OkStatus(),
        absl::DataLossError("tail boom"));
  });
  RegisterProfilerFactory([&](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>(
        "flaky", &flaky_collects, &first_consumed, /*fail_on_call=*/2,
        absl::InternalError("mid-run consume"));
  });

  auto session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(session->Status(), IsOk());
  first_consumed.WaitForNotification();
  EXPECT_THAT(session->Stop(), IsOk());

  std::vector<XSpace> spaces = session->SerializeChunks();
  ASSERT_FALSE(spaces.empty());
  EXPECT_EQ(streaming_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failed_start_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failed_stop_collects.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failing_tail_collects.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(flaky_collects.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(PlaneNames(spaces.back()), Contains(StartsWith("chunk_")));
  EXPECT_THAT(spaces.back().errors(),
              UnorderedElementsAre(
                  HasSubstr("device busy"), HasSubstr("stop boom"),
                  HasSubstr("tail boom"), HasSubstr("mid-run consume")));
}

TEST_F(ProfilerSessionSerializeChunksTest,
       CreatesSingleSpaceForFailingOrMetadataTailAndKeepsEmptyOtherwise) {
  RegisterProfilerFactory([](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>(
        "chunk", /*collect_calls=*/nullptr, /*first_consumed=*/nullptr,
        /*fail_on_call=*/0, absl::OkStatus(), /*fail_serialize=*/true);
  });
  RegisterProfilerFactory([](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>(
        "", nullptr, absl::OkStatus(), absl::InternalError("empty tail boom"));
  });
  auto failing_session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(failing_session->Stop(), IsOk());
  std::vector<XSpace> failing_spaces = failing_session->SerializeChunks();
  ASSERT_EQ(failing_spaces.size(), 1);
  EXPECT_THAT(failing_spaces[0].errors(),
              ElementsAre(HasSubstr("empty tail boom")));

  ClearRegisteredProfilersForTest();
  RegisterProfilerFactory([](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>(
        "chunk", /*collect_calls=*/nullptr, /*first_consumed=*/nullptr,
        /*fail_on_call=*/0, absl::OkStatus(), /*fail_serialize=*/true);
  });
  RegisterProfilerFactory([](const tensorflow::ProfileOptions&) {
    return std::make_unique<NonStreamingProfiler>("meta", nullptr);
  });
  auto meta_session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(meta_session->Stop(), IsOk());
  std::vector<XSpace> meta_spaces = meta_session->SerializeChunks();
  ASSERT_EQ(meta_spaces.size(), 1);
  EXPECT_THAT(PlaneNames(meta_spaces[0]), Contains("meta"));

  ClearRegisteredProfilersForTest();
  RegisterProfilerFactory([](const tensorflow::ProfileOptions&) {
    return std::make_unique<StreamingProfiler>(
        "chunk", /*collect_calls=*/nullptr, /*first_consumed=*/nullptr,
        /*fail_on_call=*/0, absl::OkStatus(), /*fail_serialize=*/true);
  });
  auto empty_session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_THAT(empty_session->Stop(), IsOk());
  EXPECT_TRUE(empty_session->SerializeChunks().empty());
}
#endif

}  // namespace
}  // namespace profiler
}  // namespace tsl
