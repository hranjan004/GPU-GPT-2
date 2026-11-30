"""Calculator task definition v2 (shared by training, quantization, firmware checks).

Prompts (MSB first, zero padded):
  add       xxxxx+yyyyy=     x,y up to 5 digits (user sums and multiply partial sums)
  subtract  aaa-bbb=         a,b 0..255
  mul digit aaa*d=           a 0..255, d 0..9   (one step of long multiplication)
  shifts    aaa<d=  aaa>d=   a 0..255, d 0..7
  unary     Paaa= Eaaa= Oaaa= next prime / next even / next odd after a (0..255)
Answer (all): sign ('#' >=0, '~' <0) then |r| as 5 digits LSB first. e.g. 168 -> #86100
Multiplication a*b (0..255 each) is computed by the CPU orchestrating GPT steps:
  p0=a*b0, p1=a*b1, p2=a*b2 (digit steps); s=p0 (+) p1*10 (if b1) ; s=s (+) p2*100 (if b2)
  where (+) is the GPT add and *10/*100 append zero digits to the operand text.
v1 (tasks_v1.py) is the earlier format kept for reproducibility of the first experiment.
"""
VOCAB=list('0123456789')+['+','-','*','<','>','E','O','P','U','L','=','#','~','.']
TOK={c:i for i,c in enumerate(VOCAB)}
PAD=TOK['.']
CTX=18
OPS='+-*<>PEO'
ALEN=6

def is_prime(n):
    if n<2: return False
    i=2
    while i*i<=n:
        if n%i==0: return False
        i+=1
    return True

def alu(op,a,b=0):
    if op=='+': return a+b
    if op=='-': return a-b
    if op=='*': return a*b
    if op=='<': return a<<b
    if op=='>': return a>>b
    if op=='E': return a+1 if a%2 else a+2
    if op=='O': return a+2 if a%2 else a+1
    if op=='P':
        n=a+1
        while not is_prime(n): n+=1
        return n
    raise ValueError(op)

def prompt(op,a,b=0):
    if op=='+': return f'{a:05d}+{b:05d}='
    if op=='-': return f'{a:03d}-{b:03d}='
    if op in '*<>': return f'{a:03d}{op}{b}='
    return f'{op}{a:03d}='

def answer(op,a,b=0):
    r=alu(op,a,b);m=abs(r)
    return ('~' if r<0 else '#')+''.join(str((m//10**i)%10) for i in range(5))

def decode_answer(op,text):
    if len(text)!=6 or text[0] not in '#~' or any(c not in '0123456789' for c in text[1:]): return None
    m=sum(int(c)*10**i for i,c in enumerate(text[1:]))
    return -m if text[0]=='~' else m

def chain_adds():
    """Exactly the GPT additions used by long multiplication of a*b, a,b in 0..255."""
    s=set()
    for a in range(256):
        for b in range(256):
            b0,b1,b2=b%10,(b//10)%10,b//100
            acc=a*b0
            if b1: s.add((acc,10*a*b1));acc+=10*a*b1
            if b2: s.add((acc,100*a*b2))
    return s

def all_cases():
    """Deployment domain: every GPT query the calculator can issue."""
    adds={(a,b) for a in range(256) for b in range(256)}|chain_adds()
    for a,b in sorted(adds): yield '+',a,b
    for a in range(256):
        for b in range(256): yield '-',a,b
    for a in range(256):
        for d in range(10): yield '*',a,d
    for op in '<>':
        for a in range(256):
            for d in range(8): yield op,a,d
    for op in 'PEO':
        for a in range(256): yield op,a,0

def mul_chain(a,b,gpt):
    """Reference composition used by the firmware; gpt(op,x,y) returns an int (or None)."""
    b0,b1,b2=b%10,(b//10)%10,b//100
    acc=gpt('*',a,b0)
    if acc is None: return None
    for dig,scale in ((b1,10),(b2,100)):
        if dig:
            p=gpt('*',a,dig)
            if p is None: return None
            acc=gpt('+',acc,p*scale)
            if acc is None: return None
    return acc

def encode(s): return [TOK[c] for c in s]
