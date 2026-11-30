#!/usr/bin/env python3
"""Build GPU GPT-2 v2: INT4 word model on the tiled weight-streaming MATVEC engine (rtl/accel_mv.v).
Same flow as build_gpu.py (v1, kept unchanged): boot ROM, app image (editor + INT4 model),
native bit-exactness test, optional board bitstream. Does not program hardware.
Inputs : --model-dir with gpu_weights.c, gpu_model.h, int-reference-top3.txt (gpu_gpt2/quantize_word4.py)
Outputs: build/gpu2/{boot.hex,app-flash.bin}; evidence in $HW_EVIDENCE_DIR (default evidence/gpu-gpt2-v2)."""
import argparse,subprocess,json,hashlib,os,re,shutil,struct
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
ap=argparse.ArgumentParser();ap.add_argument('--model-dir',required=True);ap.add_argument('--no-board',action='store_true')
ap.add_argument('--skip-native',action='store_true');a=ap.parse_args()
e=Path(os.environ.get('HW_EVIDENCE_DIR','evidence/gpu-gpt2-v2'));e.mkdir(parents=True,exist_ok=True)
b=Path('build/gpu2');b.mkdir(parents=True,exist_ok=True);m=Path(a.model_dir)
FLASH_OFFSET=0x180000
def run(cmd,name,timeout=3600):
 p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
 (e/(name+'.log')).write_text(p.stdout)
 if p.returncode:raise RuntimeError(f'{name} failed\n'+p.stdout[-4000:])
 return p.stdout
c=sorted((Path.home()/'.espressif/tools/riscv32-esp-elf').glob('*/riscv32-esp-elf/bin/riscv32-esp-elf-gcc'))
prefix=os.environ.get('RISCV_PREFIX') or (str(c[-1])[:-3] if c else 'riscv32-unknown-elf-')
run(['python3','scripts/gen_font.py'],'gpu-font')
run(['python3','gpu_gpt2/gen_top_gpu.py'],'gpu-gen-top')
t=Path('board/top_gpu.v').read_text();pat='.ENABLE_SPRAM(1),.ENABLE_MUL(1))';assert pat in t
t=t.replace(pat,'.ENABLE_SPRAM(1),.ENABLE_MUL(1),.MATVEC(1),.MV_DOT(0))').replace('build/gpu/boot.hex','build/gpu2/boot.hex').replace('// GPU GPT-2 predictive text editor,','// GPU GPT-2 v2 (MATVEC=1: tiled INT4 weight-streaming engine, rtl/accel_mv.v) predictive text editor,',1)
Path('board/top_gpu2.v').write_text(t)
for f in ('gpu_weights.c','gpu_model.h'): shutil.copy(m/f,b/f)
base=['-mabi=ilp32','-Os','-ffreestanding','-fno-builtin','-nostdlib','-fno-pic','-msmall-data-limit=0','-Wall','-Wl,--no-relax',f'-I{b}','-Ifirmware/gpu_gpt2','-Ifirmware/gpt']
g='firmware/gpt';w='firmware/gpu_gpt2'
run([prefix+'gcc','-march=rv32i',*base,f'-DFLASH_OFFSET={FLASH_OFFSET:#x}u','-DBOOT_TITLE=" GPU GPT-2 v2 BOOT ROM (flash 1.5 MiB)    "',
     '-Wl,-T,'+g+'/boot.ld',g+'/boot_start.S',g+'/boot.c','-o',str(b/'boot.elf')],'gpu-boot-compile')
run([prefix+'objcopy','-O','binary',str(b/'boot.elf'),str(b/'boot.bin')],'gpu-boot-objcopy')
boot=(b/'boot.bin').read_bytes();assert len(boot)<=2048,len(boot)
img=boot.ljust(8192,b'\0');(b/'boot.hex').write_text(''.join('%08x\n'%int.from_bytes(img[i:i+4],'little') for i in range(0,8192,4)))
run([prefix+'gcc','-march=rv32im','-mno-div',*base,'-Wl,-T,'+w+'/app_gpu.ld','-Wl,-Map,'+str(b/'app.map'),g+'/app_start.S',w+'/editor.c',w+'/gpt_word4.c',g+'/rt.c',str(b/'gpu_weights.c'),'-o',str(b/'app.elf')],'gpu-app-compile')
run([prefix+'objcopy','-O','binary','-R','.bss','-R','.ebr',str(b/'app.elf'),str(b/'app.bin')],'gpu-app-objcopy')
run([prefix+'size','-A',str(b/'app.elf')],'gpu-app-size')
app=(b/'app.bin').read_bytes();app=app.ljust((len(app)+3)&~3,b'\0');ck=0
for i in range(0,len(app),4): ck=((ck<<1)|(ck>>31))&0xffffffff;ck^=int.from_bytes(app[i:i+4],'little')
(b/'app-flash.bin').write_bytes(struct.pack('<4I',0x43545047,len(app),ck,3)+app)
print('boot ROM bytes',len(boot),'| app image bytes',len(app),'checksum %08x'%ck,flush=True)
if not a.skip_native:
 cc=shutil.which('cc') or 'gcc'
 run([cc,'-O2','-std=c99','-Wall',f'-I{b}',f'-I{w}',w+'/native_test.c',w+'/gpt_word4.c',str(b/'gpu_weights.c'),'-o',str(b/'native_test')],'gpu-native-compile')
 print(run([str(b/'native_test'),str(m/'int-reference-top3.txt')],'gpu-native-test').strip().splitlines()[-1],flush=True)
if a.no_board: raise SystemExit(0)
src=['vendor/picorv32/picorv32.v','rtl/int8_dot.v','rtl/accelerator.v','rtl/accel_mv.v','rtl/spram128k.v','rtl/soc.v','board/uart.v','board/font8x8.v','board/display.v','board/top_gpu2.v']
n='gpu2-8'
run(['yosys','-p',f'read_verilog {" ".join(src)}; synth_ice40 -dsp -top gpu_top -json build/{n}.json; check -assert'],n+'-synth')
Path('build/gpu-clocks.py').write_text('ctx.addClock("clk", 12)\n')
run(['nextpnr-ice40','--up5k','--package','sg48','--json',f'build/{n}.json','--pcf','board/icebreaker_gpu.pcf','--pre-pack','build/gpu-clocks.py','--seed','1','--asc',f'build/{n}.asc','--report',str(e/(n+'-timing.json'))],n+'-route')
run(['icepack',f'build/{n}.asc',str(e/(n+'.bin'))],n+'-pack')
route=(e/(n+'-route.log')).read_text()
res={k:'/'.join(re.findall(rf'{k}:\s+(\d+)/\s*(\d+)',route)[-1]) for k in ('ICESTORM_LC','ICESTORM_RAM','ICESTORM_DSP','ICESTORM_PLL','ICESTORM_SPRAM')}
fmax=re.findall(r"Max frequency for clock '([^']+)': ([\d.]+) MHz \((PASS|FAIL) at ([\d.]+) MHz\)",route)
final={cl:(float(mh),pf) for cl,mh,pf,_ in fmax}
shutil.copy(b/'app-flash.bin',e/'app-flash.bin')
r={'build':'GPU GPT-2 v2 predictive text editor (INT4 MATVEC engine)','resources':res,'final_fmax_mhz':{k:v[0] for k,v in final.items()},
 'bitstream_sha256':hashlib.sha256((e/(n+'.bin')).read_bytes()).hexdigest(),'app_image_sha256':hashlib.sha256((b/'app-flash.bin').read_bytes()).hexdigest(),
 'app_image_bytes':len(app),'flash_offset':FLASH_OFFSET,
 'source_sha256':{s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in src+['board/icebreaker_gpu.pcf',w+'/editor.c',w+'/gpt_word4.c',w+'/app_gpu.ld',str(b/'gpu_weights.c')]},
 'provenance':'native C test + Yosys/nextpnr estimates; not a physical measurement'}
(e/(n+'-build.json')).write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({k:r[k] for k in ('resources','final_fmax_mhz','bitstream_sha256','app_image_bytes')},indent=2))
if any(v[1]=='FAIL' for v in final.values()):raise SystemExit('timing FAIL (post-route)')
