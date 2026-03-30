// RUN: edge-opt %s --edge-fuse-linear-relu | FileCheck %s

module {
  func.func @fuse_me() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, 2.0, 3.0]]> : tensor<1x3xf32>
    %weight = edge.constant dense<[[1.0, -1.0], [0.5, 0.25], [2.0, 1.0]]> : tensor<3x2xf32>
    %bias = edge.constant dense<[[0.5, -0.25]]> : tensor<1x2xf32>
    %0 = edge.matmul %input, %weight : tensor<1x3xf32>, tensor<3x2xf32> -> tensor<1x2xf32>
    %1 = edge.add %0, %bias : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
    %2 = edge.relu %1 : tensor<1x2xf32> -> tensor<1x2xf32>
    return %2 : tensor<1x2xf32>
  }
}

// CHECK-LABEL: func.func @fuse_me
// CHECK: %[[FUSED:.*]] = edge.fused_linear_relu
// CHECK-NOT: edge.matmul
// CHECK-NOT: edge.add
// CHECK-NOT: edge.relu
// CHECK: return %[[FUSED]]
