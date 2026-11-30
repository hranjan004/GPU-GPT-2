/* 2 KiB boot ROM: copy the app image from SPI flash offset 1 MiB into SPRAM (0x40000000).
   Image = 16-byte header {magic 'GPTC', length, checksum, version} followed by `length` bytes.
   checksum: c = rotl(c,1) ^ word over all 32-bit little-endian words. */
#include <stdint.h>
#define IO(o)   (*(volatile uint32_t *)(0x30000000u+(o)))
#define CELL(i) (*(volatile uint32_t *)(0x30001000u+4u*(i)))
#define SPRAM   ((volatile uint32_t *)0x40000000u)
#define MAGIC   0x43545047u
#ifndef FLASH_OFFSET
#define FLASH_OFFSET 0x100000u
#endif
#ifndef BOOT_TITLE
#define BOOT_TITLE " GPT-2 SMART CALCULATOR  BOOT ROM 2 KiB  "
#endif
static unsigned cur;
static void put(const char *s,unsigned attr) { while(*s) CELL(cur++)=(uint8_t)*s++|attr; }
static void at(unsigned row) { cur=(row<<5)+(row<<3); }
static void hex(uint32_t v) { for(int i=28;i>=0;i-=4) { unsigned d=(v>>i)&15u; CELL(cur++)=d<10?'0'+d:'A'+d-10; } }
static void tx(const char *s) { while(*s) { while(IO(12)&1u) {} IO(12)=(uint8_t)*s++; } }
static uint8_t spi(uint8_t b) { IO(0x10)=b; uint32_t r; while((r=IO(0x10))>>31) {} return (uint8_t)r; }
static uint32_t word(void) { uint32_t w=spi(0); w|=(uint32_t)spi(0)<<8; w|=(uint32_t)spi(0)<<16; w|=(uint32_t)spi(0)<<24; return w; }
static void fail(const char *why,uint32_t v) {
 at(6); put(" BOOT FAILED: ",0x80); put(why,0x80); at(7); put("value ",0); hex(v);
 at(9); put("Flash the app image (app-flash.bin) at the offset above",0);
 tx("BOOT FAIL "); tx(why); tx("\n");
 for(;;) {}
}
void boot_main(void) {
 for(unsigned i=0;i<1000;i++) CELL(i)=' ';
 at(0); put(BOOT_TITLE,0x80);
 at(2); put("Loading app + INT8 model from SPI flash",0);
 at(3); put("offset ",0); hex(FLASH_OFFSET); put(" -> SPRAM 0x40000000",0);
 tx("\nBOOT\n");
 IO(0x14)=1; IO(0x14)=0; spi(0xAB); IO(0x14)=1;          /* release from deep power-down */
 for(volatile int d=0;d<200;d++) {}
 IO(0x14)=0; spi(0x03); spi(FLASH_OFFSET>>16); spi((FLASH_OFFSET>>8)&255u); spi(FLASH_OFFSET&255u);
 uint32_t magic=word(),len=word(),sum=word(),ver=word();
 if(magic!=MAGIC) { IO(0x14)=1; fail("bad magic",magic); }
 if(len==0 || len>0x1E000u || (len&3u)) { IO(0x14)=1; fail("bad length",len); }
 at(4); put("image bytes ",0); hex(len); put(" ver ",0); hex(ver);
 uint32_t c=0;
 for(uint32_t i=0;i<(len>>2);i++) {
  uint32_t w=word(); SPRAM[i]=w; c=((c<<1)|(c>>31))^w;
  if((i&1023u)==0) { at(5); put("copied ",0); hex(i<<2); }
 }
 IO(0x14)=1;
 uint32_t v=0;                                           /* read back from SPRAM */
 for(uint32_t i=0;i<(len>>2);i++) { uint32_t w=SPRAM[i]; v=((v<<1)|(v>>31))^w; }
 if(c!=sum) fail("flash checksum",c);
 if(v!=sum) fail("SPRAM readback",v);
 at(5); put("copied ",0); hex(len); put("  checksum OK ",0); hex(sum);
 tx("BOOT OK\n");
 ((void (*)(void))0x40000000u)();
}
