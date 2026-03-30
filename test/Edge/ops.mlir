// RUN: edge-opt %s | FileCheck %s

module {
  func.func @basic() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, 2.0]]> : tensor<1x2xf32>
    %bias = edge.constant dense<[[0.0, 0.0]]> : tensor<1x2xf32>
    %0 = edge.add %input, %bias : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
    %1 = edge.relu %0 : tensor<1x2xf32> -> tensor<1x2xf32>
    return %1 : tensor<1x2xf32>
  }
}

// CHECK-LABEL: func.func @basic
// CHECK: %[[INPUT:.*]] = edge.constant
// CHECK: %[[BIAS:.*]] = edge.constant
// CHECK: %[[ADD:.*]] = edge.add %[[INPUT]], %[[BIAS]]
// CHECK: %[[RELU:.*]] = edge.relu %[[ADD]]
// CHECK: return %[[RELU]]
