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
#include "tsl/profiler/lib/continuous_profiler_orchestrator.h"

#include <any>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "tsl/profiler/lib/profiler_collection.h"
#include "tsl/profiler/lib/profiler_controller.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/profiler_session.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/utils/time_utils.h"
#include "xla/tsl/profiler/utils/timestamp_utils.h"

namespace tsl {
namespace profiler {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::Pointee;
using ::testing::Return;

class MockProfiler : public ProfilerInterface {
 public:
  MOCK_METHOD(absl::Status, Start, (), (override));
  MOCK_METHOD(absl::Status, Stop, (), (override));
  MOCK_METHOD(absl::Status, CollectData, (tensorflow::profiler::XSpace * space),
              (override));
  MOCK_METHOD(absl::StatusOr<ConsumeResult>, Consume, (), (override));

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    return SerializeMock(&data, space);
  }
  MOCK_METHOD(absl::Status, SerializeMock,
              (const std::any* data, tensorflow::profiler::XSpace* space));
};

// Custom Google Mock matcher to compare integers wrapped in std::any.
MATCHER_P(AnyEqInt, expected_value, "") {
  auto* val = std::any_cast<int>(&arg);
  return val != nullptr && *val == expected_value;
}

TEST(ContinuousProfilerOrchestratorTest,
     CircularBufferingAndCorrectSerialization) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // Setup Consume mock to return sequential chunks with high sizes to shrink
  // the interval
  absl::Notification consumed_enough;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count >= 4 && !consumed_enough.HasBeenNotified()) {
          consumed_enough.Notify();
        }
        return ConsumeResult{
            .data = std::any(count),
            .estimated_size_bytes = 600 * 1024 * 1024  // 600MB (>512MB)
        };
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  // Start orchestrator (spawns background loop)
  ASSERT_OK(orchestrator.Start());

  // Wait until we have consumed at least 4 chunks using notification.
  consumed_enough.WaitForNotification();

  // Stop orchestrator (terminates background loop)
  ASSERT_OK(orchestrator.Stop());

  // Verify polling interval remains at 2s.
  EXPECT_LE(orchestrator.polling_interval(), absl::Milliseconds(2000));

  // Verify that CollectData serializes the chunks in correct chronological
  // order!
  tensorflow::profiler::XSpace space;

  // We expect Serialize to be called for each chunk in order: 1, 2, 3...
  ::testing::InSequence seq;
  for (int i = 1; i <= consume_count; ++i) {
    EXPECT_CALL(*mock, SerializeMock(Pointee(AnyEqInt(i)), &space))
        .WillOnce(Return(absl::OkStatus()));
  }
  // And finally mock CollectData is called to collect remainder.
  EXPECT_CALL(*mock, CollectData(&space)).WillOnce(Return(absl::OkStatus()));

  // Call CollectData on the orchestrator.
  EXPECT_OK(orchestrator.CollectData(&space));
}

TEST(ContinuousProfilerOrchestratorTest, DynamicIntervalLowWatermarkScaling) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // Consume returns a very small chunk (1MB < 5MB low watermark)
  absl::Notification first_consumed;
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        if (!first_consumed.HasBeenNotified()) {
          first_consumed.Notify();
        }
        return ConsumeResult{
            .data = std::any(1),
            .estimated_size_bytes = 1 * 1024 * 1024  // 1MB (<5MB)
        };
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  EXPECT_EQ(orchestrator.polling_interval(), absl::Seconds(2));  // initial

  // Start
  ASSERT_OK(orchestrator.Start());

  // Wait for the first immediate consume to run and adjust the interval
  first_consumed.WaitForNotification();

  // Stop immediately
  ASSERT_OK(orchestrator.Stop());

  // Verify interval scaled up from 2s to 4s due to low watermark!
  EXPECT_EQ(orchestrator.polling_interval(), absl::Seconds(4));
}

TEST(ContinuousProfilerOrchestratorTest, SerializeChunks) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_enough;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count >= 2 && !consumed_enough.HasBeenNotified()) {
          consumed_enough.Notify();
        }
        return ConsumeResult{.data = std::any(count),
                             .estimated_size_bytes = 10 * 1024 * 1024};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_enough.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_CALL(*mock, SerializeMock(::testing::_, ::testing::_))
      .WillRepeatedly(Return(absl::InternalError("serialization error")));
  EXPECT_CALL(*mock, SerializeMock(Pointee(AnyEqInt(1)), ::testing::_))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<tensorflow::profiler::XSpace> spaces =
      orchestrator.SerializeChunks();
  EXPECT_EQ(spaces.size(), 1);
}

TEST(ContinuousProfilerOrchestratorTest, CustomMemoryBudget) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  ContinuousProfilerOrchestrator<ProfilerInterface> default_orchestrator(
      std::move(mock_profiler));
  EXPECT_EQ(default_orchestrator.max_buffer_bytes(), kDefaultMaxBufferBytes);

  auto mock_profiler2 = std::make_unique<MockProfiler>();
  ContinuousProfilerOrchestrator<ProfilerInterface> custom_orchestrator(
      std::move(mock_profiler2), 500 * 1024 * 1024);
  EXPECT_EQ(custom_orchestrator.max_buffer_bytes(), 500 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, ByteBudgetAccounting) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_2;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count <= 2) {
          if (count == 2 && !consumed_2.HasBeenNotified()) {
            consumed_2.Notify();
          }
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 25 * 1024 * 1024,  // 25MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);

  ASSERT_OK(orchestrator.Start());
  consumed_2.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 50 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);

  std::vector<std::any> chunks = orchestrator.PopBuffer();
  EXPECT_EQ(chunks.size(), 2);
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
}

TEST(ContinuousProfilerOrchestratorTest, FIFOEvictionOnMemoryCap) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_3;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count <= 3) {
          if (count == 3 && !consumed_3.HasBeenNotified()) {
            consumed_3.Notify();
          }
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 40 * 1024 * 1024,  // 40MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);  // 100MB limit

  ASSERT_OK(orchestrator.Start());
  consumed_3.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  // Chunks: 1 (40MB), 2 (40MB), 3 (40MB). Total = 120MB > 100MB limit.
  // Chunk 1 is evicted. Retained: chunks 2 & 3 (80MB).
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 80 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 40 * 1024 * 1024);

  DrainedBuffer drained = orchestrator.PopBufferWithTelemetry();
  ASSERT_EQ(drained.chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[0]), 2);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[1]), 3);
  EXPECT_EQ(drained.cumulative_dropped_chunks, 1);
  EXPECT_EQ(drained.cumulative_dropped_bytes, 40 * 1024 * 1024);

  // Buffer is empty after drain, but cumulative drop counters persist
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 40 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, OversizedChunkRejection) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 60 * 1024 * 1024,  // 60MB > 50MB limit
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 50 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 60 * 1024 * 1024);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, IdleEmptyDataChunkNoOp) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(),  // empty data (no value)
              .estimated_size_bytes = 0,
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, ZeroByteChunkWithDataIsBuffered) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(42),       // valid payload
              .estimated_size_bytes = 0,  // 0 estimated bytes
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 42);
}

TEST(ContinuousProfilerOrchestratorTest, DropCountersAccuracy) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_3;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          return ConsumeResult{
              .data = std::any(1),
              .estimated_size_bytes = 60 * 1024 * 1024,  // 60MB
          };
        }
        if (count == 2) {
          return ConsumeResult{
              .data = std::any(2),
              .estimated_size_bytes = 120 * 1024 * 1024,  // 120MB (rejected)
          };
        }
        if (count == 3) {
          consumed_3.Notify();
          return ConsumeResult{
              .data = std::any(3),
              .estimated_size_bytes =
                  60 * 1024 * 1024,  // 60MB (evicts chunk 1)
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_3.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 60 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 2);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), (120 + 60) * 1024 * 1024);

  DrainedBuffer drained = orchestrator.PopBufferWithTelemetry();
  ASSERT_EQ(drained.chunks.size(), 1);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[0]), 3);
  EXPECT_EQ(drained.cumulative_dropped_chunks, 2);
  EXPECT_EQ(drained.cumulative_dropped_bytes, 180 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, StopDrainAccounting) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(1),
              .estimated_size_bytes = 20 * 1024 * 1024,  // 20MB
          };
        }
        if (count == 2) {
          // Returned during Stop()
          return ConsumeResult{
              .data = std::any(2),
              .estimated_size_bytes = 30 * 1024 * 1024,  // 30MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 50 * 1024 * 1024);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[1]), 2);
}

struct FakeState {
  absl::Status start_status = absl::OkStatus();
  absl::Status stop_status = absl::OkStatus();
  std::string plane_name;
  int live_chunk_value = 0;
  int post_stop_chunk_value = 0;
  bool block_first_consume = false;

  absl::Notification consume_entered;
  absl::Notification release_consume;
  absl::Notification stop_entered;
  std::atomic<int> consume_calls{0};
  std::atomic<int> stop_calls{0};
  std::atomic<bool> in_consume{false};
  std::atomic<bool> stopped{false};
  std::atomic<bool> stop_saw_concurrent_consume{false};
  std::atomic<bool> post_stop_emitted{false};
};

class FakeStreamingProfiler : public ProfilerInterface {
 public:
  explicit FakeStreamingProfiler(std::shared_ptr<FakeState> state)
      : state_(std::move(state)) {}

  absl::Status Start() override { return state_->start_status; }

  absl::Status Stop() override {
    if (state_->in_consume.load(std::memory_order_acquire)) {
      state_->stop_saw_concurrent_consume.store(true,
                                                std::memory_order_release);
    }
    state_->stopped.store(true, std::memory_order_release);
    if (state_->stop_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
      state_->stop_entered.Notify();
    }
    return state_->stop_status;
  }

  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    if (!state_->plane_name.empty()) {
      space->add_planes()->set_name(state_->plane_name);
    }
    return absl::OkStatus();
  }

  absl::StatusOr<ConsumeResult> Consume() override {
    state_->in_consume.store(true, std::memory_order_release);
    const int call =
        state_->consume_calls.fetch_add(1, std::memory_order_relaxed);
    if (call == 0) {
      state_->consume_entered.Notify();
      if (state_->block_first_consume) {
        state_->release_consume.WaitForNotification();
      }
    }
    state_->in_consume.store(false, std::memory_order_release);

    if (call == 0 && state_->live_chunk_value != 0) {
      return ConsumeResult{.data = std::any(state_->live_chunk_value),
                           .estimated_size_bytes = 8};
    }
    if (state_->stopped.load(std::memory_order_acquire) &&
        state_->post_stop_chunk_value != 0 &&
        !state_->post_stop_emitted.exchange(true, std::memory_order_acq_rel)) {
      return ConsumeResult{.data = std::any(state_->post_stop_chunk_value),
                           .estimated_size_bytes = 8};
    }
    return absl::OutOfRangeError("idle");
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    if (!state_->plane_name.empty()) {
      space->add_planes()->set_name(state_->plane_name);
    }
    return absl::OkStatus();
  }

 private:
  std::shared_ptr<FakeState> state_;
};

tensorflow::ProfileOptions ContinuousOptions(
    bool raise_error_on_start_failure = false) {
  tensorflow::ProfileOptions options = ProfilerSession::DefaultOptions();
  options.set_raise_error_on_start_failure(raise_error_on_start_failure);
  (*options.mutable_advanced_configuration())["enable_continuous_profiling"]
      .set_bool_value(true);
  return options;
}

bool HasPlane(const std::vector<tensorflow::profiler::XSpace>& spaces,
              const std::string& name) {
  for (const auto& space : spaces) {
    for (const auto& plane : space.planes()) {
      if (plane.name() == name) {
        return true;
      }
    }
  }
  return false;
}

TEST(ContinuousProfilerOrchestratorTest,
     StopJoinsIngestionThreadBeforeStoppingProfiler) {
  auto state = std::make_shared<FakeState>();
  state->block_first_consume = true;
  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::make_unique<FakeStreamingProfiler>(state));

  ASSERT_OK(orchestrator.Start());
  state->consume_entered.WaitForNotification();

  absl::Status stop_status;
  std::unique_ptr<tsl::Thread> stop_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions{}, "StopCaller",
      [&]() { stop_status = orchestrator.Stop(); }));
  EXPECT_FALSE(state->stop_entered.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));

  state->release_consume.Notify();
  stop_thread.reset();

  EXPECT_OK(stop_status);
  EXPECT_EQ(state->stop_calls.load(std::memory_order_relaxed), 1);
  EXPECT_FALSE(
      state->stop_saw_concurrent_consume.load(std::memory_order_acquire));
}

TEST(ContinuousProfilerOrchestratorTest,
     StopDrainsOnceOnUnstartedRepeatedAndFailedStop) {
  auto state = std::make_shared<FakeState>();
  state->live_chunk_value = 1;
  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::make_unique<FakeStreamingProfiler>(state));

  EXPECT_OK(orchestrator.Stop());
  EXPECT_EQ(state->stop_calls.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(state->consume_calls.load(std::memory_order_relaxed), 0);

  ASSERT_OK(orchestrator.Start());
  state->consume_entered.WaitForNotification();
  EXPECT_OK(orchestrator.Stop());
  const int calls_after_first_stop =
      state->consume_calls.load(std::memory_order_relaxed);
  EXPECT_OK(orchestrator.Stop());
  EXPECT_EQ(state->stop_calls.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(state->consume_calls.load(std::memory_order_relaxed),
            calls_after_first_stop);

  auto failing_stop = std::make_shared<FakeState>();
  failing_stop->stop_status = absl::InternalError("stop failed");
  failing_stop->post_stop_chunk_value = 7;
  ContinuousProfilerOrchestrator<ProfilerInterface> failing_orchestrator(
      std::make_unique<FakeStreamingProfiler>(failing_stop));

  ASSERT_OK(failing_orchestrator.Start());
  failing_stop->consume_entered.WaitForNotification();
  EXPECT_THAT(failing_orchestrator.Stop(),
              StatusIs(absl::StatusCode::kInternal));
  std::vector<std::any> chunks = failing_orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 7);

  EXPECT_OK(failing_orchestrator.Stop());
  EXPECT_TRUE(failing_orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest,
     PartialStartPollsHealthyChildAndDestructorJoinsBeforeStop) {
  auto failing = std::make_shared<FakeState>();
  failing->start_status = absl::InternalError("child failed");
  auto healthy = std::make_shared<FakeState>();
  healthy->live_chunk_value = 42;

  std::vector<std::unique_ptr<ProfilerInterface>> children;
  children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<FakeStreamingProfiler>(failing)));
  children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<FakeStreamingProfiler>(healthy)));
  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::make_unique<ProfilerCollection>(std::move(children)));

  EXPECT_THAT(orchestrator.Start(), StatusIs(absl::StatusCode::kInternal));
  healthy->consume_entered.WaitForNotification();
  EXPECT_THAT(orchestrator.Stop(), StatusIs(absl::StatusCode::kAborted));
  EXPECT_EQ(failing->stop_calls.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(failing->consume_calls.load(std::memory_order_relaxed), 0);

  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_FALSE(chunks.empty());
  const auto* slots = std::any_cast<std::vector<std::any>>(&chunks[0]);
  ASSERT_NE(slots, nullptr);
  ASSERT_EQ(slots->size(), 2);
  EXPECT_FALSE((*slots)[0].has_value());
  ASSERT_TRUE((*slots)[1].has_value());
  EXPECT_EQ(std::any_cast<int>((*slots)[1]), 42);

  auto failing_dtor = std::make_shared<FakeState>();
  failing_dtor->start_status = absl::InternalError("child failed");
  auto healthy_dtor = std::make_shared<FakeState>();
  healthy_dtor->block_first_consume = true;

  std::vector<std::unique_ptr<ProfilerInterface>> dtor_children;
  dtor_children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<FakeStreamingProfiler>(failing_dtor)));
  dtor_children.push_back(std::make_unique<ProfilerController>(
      std::make_unique<FakeStreamingProfiler>(healthy_dtor)));
  auto dtor_orchestrator =
      std::make_unique<ContinuousProfilerOrchestrator<ProfilerInterface>>(
          std::make_unique<ProfilerCollection>(std::move(dtor_children)));

  EXPECT_THAT(dtor_orchestrator->Start(),
              StatusIs(absl::StatusCode::kInternal));
  healthy_dtor->consume_entered.WaitForNotification();

  std::unique_ptr<tsl::Thread> destroy_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions{}, "DestroyOrchestrator",
      [&]() { dtor_orchestrator.reset(); }));
  EXPECT_FALSE(healthy_dtor->stop_entered.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));

  healthy_dtor->release_consume.Notify();
  destroy_thread.reset();
  EXPECT_EQ(healthy_dtor->stop_calls.load(std::memory_order_relaxed), 1);
  EXPECT_FALSE(healthy_dtor->stop_saw_concurrent_consume.load(
      std::memory_order_acquire));
  EXPECT_EQ(failing_dtor->stop_calls.load(std::memory_order_relaxed), 0);
}

#if !defined(IS_MOBILE_PLATFORM)
class ContinuousProfilerSessionTest : public ::testing::Test {
 protected:
  void SetUp() override { ClearRegisteredProfilersForTest(); }
  void TearDown() override { ClearRegisteredProfilersForTest(); }
};

TEST_F(ContinuousProfilerSessionTest,
       PartialStartKeepsHealthyChunksAndStrictStartCleansUp) {
  auto failing = std::make_shared<FakeState>();
  failing->start_status = absl::InternalError("child start failed");
  auto healthy = std::make_shared<FakeState>();
  healthy->live_chunk_value = 1;
  healthy->plane_name = "healthy_events";

  RegisterProfilerFactory([failing](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(failing);
  });
  RegisterProfilerFactory([healthy](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(healthy);
  });

  auto session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_OK(session->Status());
  healthy->consume_entered.WaitForNotification();
  EXPECT_OK(session->Stop());
  EXPECT_TRUE(HasPlane(session->SerializeChunks(), "healthy_events"));

  ClearRegisteredProfilersForTest();
  auto strict_failing = std::make_shared<FakeState>();
  strict_failing->start_status = absl::InternalError("strict start failed");
  auto strict_healthy = std::make_shared<FakeState>();
  RegisterProfilerFactory([strict_failing](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(strict_failing);
  });
  RegisterProfilerFactory([strict_healthy](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(strict_healthy);
  });

  auto strict_session = ProfilerSession::Create(
      ContinuousOptions(/*raise_error_on_start_failure=*/true));
  EXPECT_THAT(
      strict_session->Status(),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("strict start failed")));
  EXPECT_EQ(strict_healthy->stop_calls.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(strict_failing->stop_calls.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(strict_failing->consume_calls.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(
      strict_session->Stop(),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("strict start failed")));

  tensorflow::profiler::XSpace space;
  EXPECT_THAT(
      strict_session->CollectData(&space),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("strict start failed")));

  // While the failed session object stays alive, a new session acquires lock.
  ClearRegisteredProfilersForTest();
  auto next_session =
      ProfilerSession::Create(ProfilerSession::DefaultOptions());
  EXPECT_OK(next_session->Status());
}

TEST_F(ContinuousProfilerSessionTest,
       OverlappingSessionDoesNotReleaseActiveLock) {
  auto state = std::make_shared<FakeState>();
  RegisterProfilerFactory([state](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(state);
  });

  auto first = ProfilerSession::Create(ContinuousOptions());
  ASSERT_OK(first->Status());

  auto second = ProfilerSession::Create(ContinuousOptions());
  EXPECT_THAT(second->Status(), StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(second->Stop(), StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_TRUE(second->SerializeChunks().empty());

  auto third = ProfilerSession::Create(ContinuousOptions());
  EXPECT_THAT(third->Status(), StatusIs(absl::StatusCode::kAlreadyExists));

  EXPECT_OK(first->Stop());
  (void)first->SerializeChunks();

  auto fourth = ProfilerSession::Create(ContinuousOptions());
  EXPECT_OK(fourth->Status());
  EXPECT_OK(fourth->Stop());
}

TEST_F(ContinuousProfilerSessionTest, RepeatedStopPreservesFirstStopTimestamp) {
  auto cont_state = std::make_shared<FakeState>();
  cont_state->post_stop_chunk_value = 1;
  cont_state->plane_name = "post_stop_only";
  RegisterProfilerFactory([cont_state](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(cont_state);
  });

  auto cont_session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_OK(cont_session->Status());
  ASSERT_OK(cont_session->Stop());
  const uint64_t after_cont_stop_ns = GetCurrentTimeNanos();
  absl::SleepFor(absl::Milliseconds(2));
  EXPECT_OK(cont_session->Stop());

  std::vector<tensorflow::profiler::XSpace> spaces =
      cont_session->SerializeChunks();
  ASSERT_FALSE(spaces.empty());
  EXPECT_TRUE(HasPlane(spaces, "post_stop_only"));
  for (const auto& space : spaces) {
    std::optional<std::pair<uint64_t, uint64_t>> timestamps =
        GetSessionTimestamps(space);
    ASSERT_TRUE(timestamps.has_value());
    EXPECT_GT(timestamps->first, 0);
    EXPECT_GE(timestamps->second, timestamps->first);
    EXPECT_LE(timestamps->second, after_cont_stop_ns);
  }

  ClearRegisteredProfilersForTest();
  auto oneshot_state = std::make_shared<FakeState>();
  oneshot_state->plane_name = "one_shot_only";
  RegisterProfilerFactory([oneshot_state](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(oneshot_state);
  });

  auto oneshot = ProfilerSession::Create(ProfilerSession::DefaultOptions());
  ASSERT_OK(oneshot->Status());
  ASSERT_OK(oneshot->Stop());
  const uint64_t after_oneshot_stop_ns = GetCurrentTimeNanos();
  absl::SleepFor(absl::Milliseconds(2));
  EXPECT_OK(oneshot->Stop());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(oneshot->CollectData(&space));
  std::optional<std::pair<uint64_t, uint64_t>> timestamps =
      GetSessionTimestamps(space);
  ASSERT_TRUE(timestamps.has_value());
  EXPECT_GT(timestamps->first, 0);
  EXPECT_GE(timestamps->second, timestamps->first);
  EXPECT_LE(timestamps->second, after_oneshot_stop_ns);
}

TEST_F(ContinuousProfilerSessionTest,
       SerializeChunksStopsLiveSessionBeforeSerializing) {
  auto state = std::make_shared<FakeState>();
  state->block_first_consume = true;
  state->post_stop_chunk_value = 1;
  state->plane_name = "final_chunk";
  RegisterProfilerFactory([state](const tensorflow::ProfileOptions&) {
    return std::make_unique<FakeStreamingProfiler>(state);
  });

  auto session = ProfilerSession::Create(ContinuousOptions());
  ASSERT_OK(session->Status());
  state->consume_entered.WaitForNotification();

  std::vector<tensorflow::profiler::XSpace> spaces;
  std::unique_ptr<tsl::Thread> serialize_thread(
      tsl::Env::Default()->StartThread(
          tsl::ThreadOptions{}, "SerializeCaller",
          [&]() { spaces = session->SerializeChunks(); }));
  EXPECT_FALSE(state->stop_entered.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));

  state->release_consume.Notify();
  serialize_thread.reset();

  EXPECT_FALSE(
      state->stop_saw_concurrent_consume.load(std::memory_order_acquire));
  EXPECT_TRUE(HasPlane(spaces, "final_chunk"));

  ClearRegisteredProfilersForTest();
  auto next_session =
      ProfilerSession::Create(ProfilerSession::DefaultOptions());
  EXPECT_OK(next_session->Status());
}
#endif

}  // namespace
}  // namespace profiler
}  // namespace tsl
