"""Frozen native Qwen3.5 selection contract; logical bytes include overlapping native regions."""
def selected(rows,indices):
    out=[]
    for original in indices:
        if type(original) is not int or original<0: raise ValueError('invalid expanded index')
        index=original
        for row_id,row in enumerate(rows):
            if len(row)!=5 or any(type(v) is not int for v in row): raise ValueError('invalid Nx5 row')
            address,size,device,stride,count=row
            if min(address,size,stride,count)<=0: raise ValueError('invalid descriptor')
            if index<count:
                out.append(dict(row=row_id,block=index,address=address+index*stride,size=size,device=device));break
            index-=count
        else: raise ValueError('expanded selection out of range')
    return out

def validate(a,b):
    if len(a)!=78 or len(b)!=78: raise ValueError('wrong hybrid selection count')
    for side in (a,b):
        if len({(x['row'],x['block']) for x in side})!=78: raise ValueError('duplicate selection')
        if any(x['block']<0 or x['address']<=0 for x in side): raise ValueError('invalid physical selection')
        sizes=[x['size'] for x in side]
        if sizes.count(12288)!=54 or sizes.count(1048576)!=18 or sizes.count(1179648)!=6: raise ValueError('wrong hybrid regions')
        if [x['row'] for x in side]!=list(range(6,30))*3+list(range(6)): raise ValueError('wrong native region order')
    if [(x['row'],x['size']) for x in a]!=[(x['row'],x['size']) for x in b]: raise ValueError('local/remote layout differs')
    return sum(x['size'] for x in a)
