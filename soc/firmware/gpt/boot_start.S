.section .text.start
.global _start
_start:
  li sp, 0x40020000      # stack at top of SPRAM
  call boot_main
1: j 1b
