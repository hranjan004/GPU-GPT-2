ENTRY(_start)
SECTIONS {
 . = 0x40000000;
 .text : { *(.text.start) *(.text*) }
 .rodata : { *(.rodata*) *(.srodata*) }
 .data : { *(.data*) *(.sdata*) }
 . = ALIGN(4);
 __image_end = .;
 .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) . = ALIGN(4); __bss_end = .; }
 /* EBR 0x800-0x1FFF: free after the boot ROM has jumped here (KV cache, screen shadow) */
 .ebr 0x800 (NOLOAD) : { __ebr_start = .; *(.ebr*) . = ALIGN(4); __ebr_end = .; }
 ASSERT(__ebr_end <= 0x2000, "EBR section exceeds 8 KiB RAM")
 ASSERT(__image_end - 0x40000000 <= 0x1E000, "app image exceeds 120 KiB")
 ASSERT(__bss_end <= 0x4001F800, "bss leaves under 2 KiB for the stack")
}
