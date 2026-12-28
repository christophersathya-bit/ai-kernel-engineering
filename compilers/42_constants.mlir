// Lecture 42: the compiler calculates 6 x 7 and removes + 0.
func.func @g(%x: i32) -> i32 {
  %a = arith.constant 6 : i32
  %b = arith.constant 7 : i32
  %c = arith.muli %a, %b : i32
  %z = arith.constant 0 : i32
  %d = arith.addi %x, %z : i32
  %r = arith.addi %d, %c : i32
  return %r : i32
}
