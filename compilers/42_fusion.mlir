// Lecture 42: two loops (x 2, then + 1) become one loop.
#id = affine_map<(d0) -> (d0)>
func.func @f(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %two = arith.constant 2.0 : f32
  %one = arith.constant 1.0 : f32
  %e = tensor.empty() : tensor<1024xf32>
  %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%x : tensor<1024xf32>) outs(%e : tensor<1024xf32>) {
    ^bb0(%v: f32, %o: f32):
      %r = arith.mulf %v, %two : f32
      linalg.yield %r : f32
  } -> tensor<1024xf32>
  %b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : tensor<1024xf32>) outs(%e : tensor<1024xf32>) {
    ^bb0(%v: f32, %o: f32):
      %r = arith.addf %v, %one : f32
      linalg.yield %r : f32
  } -> tensor<1024xf32>
  return %b : tensor<1024xf32>
}
