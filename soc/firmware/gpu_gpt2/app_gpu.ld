/* GPU GPT-2 v2 app: like firmware/gpt/app.ld, but the whole 8 KiB EBR (from 0x100) is reused after the boot
   ROM has jumped to SPRAM. Safe because this build has power-on reset only (UBTN is a user input), and a
   power cycle reconfigures the FPGA, which reloads the boot ROM into EBR. */
ENTRY(_start)
SECTIONS {
 . = 0x40000000;
 .text : { *(.text.start) *(.text*) }
 .rodata : { *(.rodata*) *(.srodata*) }
 .data : { *(.data*) *(.sdata*) }
 . = ALIGN(4);
 __image_end = .;
 .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) . = ALIGN(4); __bss_end = .; }
 .ebr 0x100 (NOLOAD) : { __ebr_start = .; *(.ebr*) . = ALIGN(4); __ebr_end = .; }
 ASSERT(__ebr_end <= 0x2000, "EBR section exceeds 8 KiB RAM")
 ASSERT(__image_end - 0x40000000 <= 0x1E000, "app image exceeds the boot ROM limit (120 KiB)")
 ASSERT(__bss_end <= 0x4001F800, "bss leaves under 2 KiB for the stack")
}
