// RUN: edge-opt %s --edge-shape-inference | FileCheck %s

module {
  func.func @shapes() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, 2.0, 3.0]]> : tensor<1x3xf32>
    %weight = edge.constant dense<[[1.0, -1.0], [0.5, 0.25], [2.0, 1.0]]> : tensor<3x2xf32>
    %0 = edge.matmul %input, %weight : tensor<1x3xf32>, tensor<3x2xf32> -> tensor<1x2xf32>
    return %0 : tensor<1x2xf32>
  }
}

// CHECK-LABEL: func.func @shapes
// CHECK: edge.constant {{.*}} edge.inferred_shape = [1, 3]
// CHECK: edge.constant {{.*}} edge.inferred_shape = [3, 2]
// CHECK: edge.matmul {{.*}} edge.inferred_shape = [1, 2]
