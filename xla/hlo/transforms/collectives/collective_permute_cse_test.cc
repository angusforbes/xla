/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/collective_permute_cse.h"

#include <gtest/gtest.h>

#include <optional>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace {

class CollectivePermuteCSETest : public HloHardwareIndependentTestBase {
 public:
  void CheckCollectivePermuteCSE(absl::string_view hlo,
                                 std::optional<absl::string_view> expected,
                                 bool enable_enzyme_comms_opt = false) {
    auto config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(
        enable_enzyme_comms_opt);
    RunAndFilecheckHloRewrite(
        hlo, CollectivePermuteCSE{}, expected, [](HloModule*) {}, &config);
  }
};

TEST_F(CollectivePermuteCSETest, RemovesIdenticalPermutes) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SortedPairsMatch) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}, {1,2}}
  c2 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{1,2}, {0,1}}
  ROOT root = (f32[100], f32[100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlices) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlicesSmallBeforeLarge) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlicesSmallBeforeLargeMultiple) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c3 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50], f32[100]) tuple(c1, c2, c3)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest,
       SubsetPermuteSlicesSmallBeforeLargeReachability) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}, control-predecessors={c2}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteTwoSlices) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice_large = f32[80] slice(p0), slice={[10:90]}
  slice_small = f32[50] slice(p0), slice={[20:70]}
  c_large = f32[80] collective-permute(slice_large), channel_id=1, source_target_pairs={{0,1}}
  c_small = f32[50] collective-permute(slice_small), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[80], f32[50]) tuple(c_large, c_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[S1:.*]] = {{.*}} slice(%[[P0]]), slice={[10:90]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[S1]])
// CHECK: %[[S2:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[S2]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSliceOfSlicedOperand) {
  // The small slice's bounds are relative to the large permute's operand, which
  // is itself a slice with a non-zero start.
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[1,8] parameter(0)
  large = f32[1,2] slice(p0), slice={[0:1], [1:3]}
  c_large = f32[1,2] collective-permute(large), channel_id=1, source_target_pairs={{1,0},{2,1},{3,2}}
  small = f32[1,1] slice(large), slice={[0:1], [0:1]}
  c_small = f32[1,1] collective-permute(small), channel_id=2, source_target_pairs={{1,0},{2,1},{3,2}}
  ROOT root = (f32[1,2], f32[1,1]) tuple(c_large, c_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[LARGE:.*]] = {{.*}} slice(%{{.*}}), slice={[0:1], [1:3]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[LARGE]])
// CHECK: %[[SLICE:.*]] = f32[1,1]{{.*}} slice(%[[C1]]), slice={[0:1], [0:1]}
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, NestedSliceContained) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  large = f32[4,50] slice(p0), slice={[0:4], [0:50]}
  c1 = f32[4,50] collective-permute(large), channel_id=1, source_target_pairs={{0,1}}
  levels = f32[2,100] slice(p0), slice={[1:3], [0:100]}
  small = f32[1,50] slice(levels), slice={[0:1], [0:50]}
  c2 = f32[1,50] collective-permute(small), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,50], f32[1,50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[LARGE:.*]] = {{.*}} slice(%{{.*}}), slice={[0:4], [0:50]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[LARGE]])
// CHECK: %[[SLICE:.*]] = f32[1,50]{{.*}} slice(%[[C1]]), slice={[1:2], [0:50]}
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, NestedSlicesSameWindow) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  levels = f32[2,100] slice(p0), slice={[1:3], [0:100]}
  w2 = f32[1,100] slice(levels), slice={[0:1], [0:100]}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(
// CHECK-NOT: collective-permute(
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsUnionIsWholeArray) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[3,100] slice(p0), slice={[0:3], [0:100]}
  w2 = f32[3,100] slice(p0), slice={[1:4], [0:100]}
  c1 = f32[3,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[3,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[3,100], f32[3,100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[CP:.*]] = f32[4,100]{{.*}} collective-permute(%[[P0]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[0:3], [0:100]}
// CHECK-DAG: %[[B:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[1:4], [0:100]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsUnionIsSlice) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,50] slice(p0), slice={[0:1], [0:50]}
  w2 = f32[1,50] slice(p0), slice={[1:2], [0:50]}
  c1 = f32[1,50] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,50] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,50], f32[1,50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[U:.*]] = f32[2,50]{{.*}} slice(%[[P0]]), slice={[0:2], [0:50]}
// CHECK: %[[CP:.*]] = f32[2,50]{{.*}} collective-permute(%[[U]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[1,50]{{.*}} slice(%[[CP]]), slice={[0:1], [0:50]}
// CHECK-DAG: %[[B:.*]] = f32[1,50]{{.*}} slice(%[[CP]]), slice={[1:2], [0:50]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, ThreeWindowsUnion) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  w3 = f32[3,100] slice(p0), slice={[1:4], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  c3 = f32[3,100] collective-permute(w3), channel_id=3, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100], f32[3,100]) tuple(c1, c2, c3)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[CP:.*]] = f32[4,100]{{.*}} collective-permute(%[[P0]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[1,100]{{.*}} slice(%[[CP]]), slice={[0:1], [0:100]}
// CHECK-DAG: %[[B:.*]] = f32[1,100]{{.*}} slice(%[[CP]]), slice={[1:2], [0:100]}
// CHECK-DAG: %[[C:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[1:4], [0:100]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]], %[[C]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, DisjointWindowsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[2:3], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, WindowsDifferingInTwoDimsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,50] slice(p0), slice={[0:1], [0:50]}
  w2 = f32[1,50] slice(p0), slice={[1:2], [50:100]}
  c1 = f32[1,50] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,50] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,50], f32[1,50]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsDifferentPairsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{1,0}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, StridedSliceChainNotComposed) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[8,100] parameter(0)
  even = f32[4,100] slice(p0), slice={[0:8:2], [0:100]}
  w1 = f32[1,100] slice(even), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest,
       DoesNotMergeCrossPartitionWithCrossReplicaOfSameOperand) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_partition = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_replica = f32[4,10] collective-permute(x), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,10], f32[4,10]) tuple(cp_partition, cp_replica)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeThroughConcatenateSamePairs) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,56,56] parameter(0)
  s_large = f32[4,3,56] slice(x), slice={[0:4], [0:3], [0:56]}
  cp_large = f32[4,3,56] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  s_hi = f32[4,3,56] slice(x), slice={[0:4], [53:56], [0:56]}
  cp_hi = f32[4,3,56] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  cat = f32[4,62,56] concatenate(cp_hi, x, cp_large), dimensions={1}
  mid = f32[4,56,56] slice(cat), slice={[0:4], [3:59], [0:56]}
  s_small = f32[1,1,56] slice(mid), slice={[0:1], [0:1], [0:56]}
  cp_small = f32[1,1,56] collective-permute(s_small), channel_id=3, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  ROOT root = (f32[4,62,56], f32[1,1,56]) tuple(cat, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[CP_HI:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_hi)
// CHECK-DAG: %[[CP_LARGE:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK: %[[SLICE:.*]] = f32[1,1,56]{{.*}} slice(%[[CP_LARGE]]), slice={[0:1], [0:1], [0:56]}
// CHECK: ROOT {{.*}} tuple(%cat, %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, DoesNotUnionWindowsThroughConcatenates) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  h = f32[4,2] parameter(1)
  cat_a = f32[4,12] concatenate(x, h), dimensions={1}
  cat_b = f32[4,12] concatenate(h, x), dimensions={1}
  s_a = f32[4,2] slice(cat_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(cat_b), slice={[0:4], [4:6]}
  cp_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(cp_a, cp_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotCrossOptimizationBarrier) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,56] parameter(0)
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,60] concatenate(x, cp_large), dimensions={1}
  bar = f32[4,60] opt-barrier(cat)
  s_small = f32[4,2] slice(bar), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,60], f32[4,2]) tuple(bar, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotFormCycleThroughConcatenate) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_small = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,12] concatenate(cp_small, x), dimensions={1}
  s_large = f32[4,4] slice(cat), slice={[0:4], [2:6]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,12], f32[4,4]) tuple(cat, cp_large)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       DoesNotFormCycleThroughConcatenateAfterSubsumption) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_first = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_first = f32[4,2] collective-permute(s_first), channel_id=1, source_target_pairs={{0,1},{1,0}}
  s_second = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_second = f32[4,4] collective-permute(s_second), channel_id=2, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,12] concatenate(cp_first, x), dimensions={1}
  s_third = f32[4,6] slice(cat), slice={[0:4], [2:8]}
  cp_third = f32[4,6] collective-permute(s_third), channel_id=3, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,4], f32[4,6]) tuple(cp_second, cp_third)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP_SECOND:.*]] = f32[4,4]{{.*}} collective-permute(%s_second)
// CHECK: %[[HALO:.*]] = f32[4,2]{{.*}} slice(%[[CP_SECOND]]), slice={[0:4], [0:2]}
// CHECK: %cat = f32[4,12]{{.*}} concatenate(%[[HALO]], %x)
// CHECK: %[[CP_THIRD:.*]] = f32[4,6]{{.*}} collective-permute(%s_third)
// CHECK: ROOT {{.*}} tuple(%[[CP_SECOND]], %[[CP_THIRD]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedFusionAfterConcatenateSubsumptionDoesNotFormCycle) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p = (f32[4,10], f32[4,10]) parameter(0)
  u = f32[4,2] parameter(1)
  i0 = s32[] constant(0)
  hi = f32[4,10] get-tuple-element(p), index=0
  lo = f32[4,10] get-tuple-element(p), index=1
  upd_hi = f32[4,10] dynamic-update-slice(hi, u, i0, i0)
  s_hi = f32[4,2] slice(upd_hi), slice={[0:4], [2:4]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  cat = f32[4,12] concatenate(u, upd_hi), dimensions={1}
  s_dup = f32[4,2] slice(cat), slice={[0:4], [4:6]}
  c_dup = f32[4,2] collective-permute(s_dup), channel_id=2, source_target_pairs={{0,1}}
  upd_lo = f32[4,10] dynamic-update-slice(lo, c_hi, i0, i0)
  s_lo = f32[4,2] slice(upd_lo), slice={[0:4], [2:4]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=3, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2], f32[4,2]) tuple(c_hi, c_dup, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C_HI:.*]] = f32[4,2]{{.*}} collective-permute(%s_hi)
// CHECK: %[[C_LO:.*]] = f32[4,2]{{.*}} collective-permute(%s_lo)
// CHECK: ROOT {{.*}} tuple(%[[C_HI]], %[[C_HI]], %[[C_LO]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       DoesNotMixCrossPartitionAndCrossReplicaSamePairs) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,14] concatenate(x, cp_large), dimensions={1}
  s_small = f32[4,2] slice(cat), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,14], f32[4,2]) tuple(cat, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsCrossReplica) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_large = f32[4,10] collective-permute(x), source_target_pairs={{0,1},{1,2},{2,3}}
  s_small = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), source_target_pairs={{0,1},{1,2}}
  ROOT root = (f32[4,10], f32[4,2]) tuple(cp_large, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP_LARGE:.*]] = f32[4,10]{{.*}} collective-permute(%x)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP_LARGE]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[RID:.*]] = u32[] replica-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[4]{{.*}} constant({0, 1, 1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[RID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[4,2]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[4,2]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[4,2]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%[[CP_LARGE]], %[[SEL]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsWhenSmallPrecedesLarge) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_small = f32[4,2] slice(x), slice={[0:4], [1:3]}
  cp_small = f32[4,2] collective-permute(s_small), channel_id=1, source_target_pairs={{1,0}}
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,4]) tuple(cp_small, cp_large)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[PID:.*]] = u32[] partition-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[2]{{.*}} constant({1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[PID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[4,2]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[CP_LARGE:.*]] = f32[4,4]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP_LARGE]]), slice={[0:4], [1:3]}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[4,2]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[4,2]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%[[SEL]], %[[CP_LARGE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotMixCrossPartitionAndCrossReplica) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_large = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  s_small = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), source_target_pairs={{0,1}}
  ROOT root = (f32[4,10], f32[4,2]) tuple(cp_large, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsThroughConcatenateWithMask) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,56,56] parameter(0)
  s_large = f32[4,3,56] slice(x), slice={[0:4], [0:3], [0:56]}
  cp_large = f32[4,3,56] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  s_hi = f32[4,3,56] slice(x), slice={[0:4], [53:56], [0:56]}
  cp_hi = f32[4,3,56] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  cat = f32[4,62,56] concatenate(cp_hi, x, cp_large), dimensions={1}
  mid = f32[4,56,56] slice(cat), slice={[0:4], [3:59], [0:56]}
  s_small = f32[1,1,56] slice(mid), slice={[3:4], [0:1], [0:56]}
  cp_small = f32[1,1,56] collective-permute(s_small), channel_id=3, source_target_pairs={{1,0},{3,2}}
  ROOT root = (f32[4,62,56], f32[1,1,56]) tuple(cat, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[CP_HI:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_hi)
// CHECK-DAG: %[[CP_LARGE:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[1,1,56]{{.*}} slice(%[[CP_LARGE]]), slice={[3:4], [0:1], [0:56]}
// CHECK-DAG: %[[PID:.*]] = u32[] partition-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[4]{{.*}} constant({1, 0, 1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[PID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[1,1,56]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[1,1,56]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[1,1,56]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%cat, %[[SEL]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest,
       PairedFusionAfterSubsetSubsumptionDoesNotFormCycle) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p = (f32[4,10], f32[4,10]) parameter(0)
  u = f32[4,2] parameter(1)
  i0 = s32[] constant(0)
  hi = f32[4,10] get-tuple-element(p), index=0
  lo = f32[4,10] get-tuple-element(p), index=1
  upd_hi = f32[4,10] dynamic-update-slice(hi, u, i0, i0)
  s_hi = f32[4,2] slice(upd_hi), slice={[0:4], [2:4]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1},{1,0}}
  c_sub = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  upd_lo = f32[4,10] dynamic-update-slice(lo, c_sub, i0, i0)
  s_lo = f32[4,2] slice(upd_lo), slice={[0:4], [2:4]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=3, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C_HI:.*]] = f32[4,2]{{.*}} collective-permute(%s_hi)
// CHECK: %[[SEL:.*]] = f32[4,2]{{.*}} select({{.*}}, %[[C_HI]], {{.*}})
// CHECK: %upd_lo = f32[4,10]{{.*}} dynamic-update-slice(%lo, %[[SEL]], %i0, %i0)
// CHECK: %[[C_LO:.*]] = f32[4,2]{{.*}} collective-permute(%s_lo)
// CHECK: ROOT {{.*}} tuple(%[[C_HI]], %[[C_LO]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromX64SplitFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedHiLoSlicesNotFusedAcrossPartitionsAndReplicas) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromFastTwoSumFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  a = f32[4,100] parameter(0)
  b = f32[4,100] parameter(1)
  cond = pred[4,100] parameter(2)
  zero = f32[4,100] parameter(3)
  hi_raw = f32[4,100] add(a, b)
  t = f32[4,100] subtract(hi_raw, a)
  lo_raw = f32[4,100] subtract(b, t)
  hi = f32[4,100] select(cond, hi_raw, zero)
  lo = f32[4,100] select(cond, lo_raw, zero)
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromKnuthTwoSumFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f32[4,100] parameter(0)
  rhs = f32[4,100] parameter(1)
  hi = f32[4,100] add(lhs, rhs)
  rhs_virtual = f32[4,100] subtract(hi, lhs)
  lhs_virtual = f32[4,100] subtract(hi, rhs_virtual)
  lhs_error = f32[4,100] subtract(lhs, lhs_virtual)
  rhs_error = f32[4,100] subtract(rhs, rhs_virtual)
  lo = f32[4,100] add(lhs_error, rhs_error)
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedHiLoSlicesFromAdjacentGetTupleElementFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  hi = f32[4,100] get-tuple-element(t), index=0
  lo = f32[4,100] get-tuple-element(t), index=1
  s_hi = f32[4,2] slice(hi), slice={[0:4], [98:100]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [98:100]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesNotFusedWhenFlagDisabled) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, UnpairedParametersNotFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  p1 = f32[4,100] parameter(1)
  slice0 = f32[4,2] slice(p0), slice={[0:4], [0:2]}
  slice1 = f32[4,2] slice(p1), slice={[0:4], [0:2]}
  c0 = f32[4,2] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[4,2] collective-permute(slice1), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c0, c1)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

}  // namespace
}  // namespace xla
