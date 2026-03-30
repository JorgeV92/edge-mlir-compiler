module {
  func.func @main() -> tensor<1x2xf32> {
    %input = edge.constant dense<[[1.0, -2.0, 0.5]]> : tensor<1x3xf32>
    %w0 = edge.constant dense<[[0.2, 0.5, -0.3], [1.0, -0.25, 0.75], [0.4, 0.1, 0.6]]> : tensor<3x3xf32>
    %b0 = edge.constant dense<[[0.1, 0.2, 0.3]]> : tensor<1x3xf32>
    %w1 = edge.constant dense<[[1.0, -1.0], [0.5, 0.75], [-0.25, 2.0]]> : tensor<3x2xf32>
    %b1 = edge.constant dense<[[0.0, 0.25]]> : tensor<1x2xf32>

    %0 = edge.matmul %input, %w0 : tensor<1x3xf32>, tensor<3x3xf32> -> tensor<1x3xf32>
    %1 = edge.add %0, %b0 : tensor<1x3xf32>, tensor<1x3xf32> -> tensor<1x3xf32>
    %2 = edge.relu %1 : tensor<1x3xf32> -> tensor<1x3xf32>

    %3 = edge.matmul %2, %w1 : tensor<1x3xf32>, tensor<3x2xf32> -> tensor<1x2xf32>
    %4 = edge.add %3, %b1 : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
    %5 = edge.relu %4 : tensor<1x2xf32> -> tensor<1x2xf32>

    return %5 : tensor<1x2xf32>
  }
}
