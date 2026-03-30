// RUN: edge-opt %s --edge-canonicalize | FileCheck %s

module {
  func.func @canonicalize() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, -2.0]]> : tensor<1x2xf32>
    %zero = edge.constant dense<[[0.0, 0.0]]> : tensor<1x2xf32>
    %0 = edge.add %input, %zero : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
    %1 = edge.relu %0 : tensor<1x2xf32> -> tensor<1x2xf32>
    %2 = edge.relu %1 : tensor<1x2xf32> -> tensor<1x2xf32>
    return %2 : tensor<1x2xf32>
  }
}

// CHECK-LABEL: func.func @canonicalize
// CHECK: %[[INPUT:.*]] = edge.constant
// CHECK-NOT: edge.add
// CHECK: %[[RELU:.*]] = edge.relu %[[INPUT]]
// CHECK-NOT: edge.relu %[[RELU]]
// CHECK: return %[[RELU]]
