"""Exact live native READ selection guard; no timing/lifetime implementation."""
def validate(operation, local, li, remote, ri):
    if operation != 'READ' or len(local)!=32 or len(remote)!=32:
        raise ValueError('unsupported native operation/layout')
    for rows in (local, remote):
        if any(len(r)!=5 or r[1]!=262144 or r[3]!=262144 or r[4]<=0 for r in rows):
            raise ValueError('unsupported physical block descriptor')
    if len(li)!=64 or len(ri)!=64 or len(set(li))!=64 or len(set(ri))!=64:
        raise ValueError('missing/duplicate selected blocks')
    def selected(rows, indices):
        result=[]
        for original in indices:
            if type(original) is not int or original<0:
                raise ValueError('invalid selection index')
            index=original
            for layer,row in enumerate(rows):
                if index<row[4]:
                    result.append((layer,row[1]));break
                index-=row[4]
            else:raise ValueError('selection outside registered blocks')
        if [x[0] for x in result]!=[i for i in range(32) for _ in range(2)]:
            raise ValueError('wrong native layer ordering')
        return result
    a,b=selected(local,li),selected(remote,ri)
    if a!=b:raise ValueError('selected sizes/layers differ')
    return sum(size for _,size in a)
