from pathlib import Path
import ast, codecs

def token_ids(rank):
    tree = ast.parse(Path(__file__).with_name('zen_source.txt').read_text())
    text = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 's')
    return [b+3 for b in codecs.decode(text, 'rot13').encode('ascii')[64*rank:64*(rank+1)]]

def balanced(n, rank, world=4):
    return [n//world + (((dst-rank)%world)<n%world) for dst in range(world)]
