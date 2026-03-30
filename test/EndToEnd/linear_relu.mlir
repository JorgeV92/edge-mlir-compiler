// RUN: edge-runner %s --function=main | FileCheck %s
// RUN: edge-runner %s --function=main --optimize | FileCheck %s --check-prefix=OPT

module {
  func.func @main() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, 2.0, 3.0]]> : tensor<1x3xf32>
    %weight = edge.constant dense<[[1.0, -1.0], [0.5, 0.25], [2.0, 1.0]]> : tensor<3x2xf32>
    %bias = edge.constant dense<[[0.5, -0.25]]> : tensor<1x2xf32>
    %0 = edge.matmul %input, %weight : tensor<1x3xf32>, tensor<3x2xf32> -> tensor<1x2xf32>
    %1 = edge.add %0, %bias : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
    %2 = edge.relu %1 : tensor<1x2xf32> -> tensor<1x2xf32>
    return %2 : tensor<1x2xf32>
  }
}

// CHECK: shape=[1, 2] values=[8.5000, 2.2500]
// OPT: shape=[1, 2] values=[8.5000, 2.2500]
