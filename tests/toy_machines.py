"""A toy machine, written the way a writer would write one in its kernel.

The kernel tests send this file's source as a cell, so it uses only what the kernel has.

`copy_machine(letters, eq, end, sep)`: on '<letter><eq>' it writes the letter, then `end`. `COPY_SPEC` is the one on the
tiny test vocabulary (tests/tiny.py): on 'a x' it writes 'a z'.
"""

from micromachines.hdl import Net, compile_net

K = 3


def copy_machine(letters, *, eq, end, sep, description="copies the letter before the trigger, then ends"):
    """letters: symbol name -> token text. sep: what the host's decode puts between two tokens ('' or ' ')."""
    syms = [*letters, "EQ"]
    si = {s: i for i, s in enumerate(syms)}
    ns = len(syms)

    def flag(net, offset, sym):  # the reader flag of `sym` at `offset` tokens back (0 = the current token)
        return net.inp(offset * ns + si[sym])

    def build():
        n1 = Net(K * ns)
        state = n1.relu(flag(n1, 0, "EQ"))
        n2 = Net(K * ns + 1)
        writes = [n2.AND(flag(n2, 0, "EQ"), flag(n2, 1, s)) for s in letters]
        ended = [n2.AND(flag(n2, 0, s), flag(n2, 1, "EQ"), flag(n2, 2, s)) for s in letters]
        return compile_net(n1, [state]), compile_net(n2, [*writes, sum(ended[1:], ended[0])])

    def reference(context):
        for text in letters.values():
            if context.endswith(f"{text}{sep}{eq}"):
                return f"{text}{sep}{end}"
        return ""

    spec = {
        "build": build, "syms": syms, "out": [*(f"O{s}" for s in letters), "END"], "key": "EQ", "K": K, "W": 4,
        "text": {**letters, "EQ": eq, **{f"O{s}": t for s, t in letters.items()}, "END": end}, "description": description,
    }
    return spec, reference


COPY_SPEC, copy_ref = copy_machine({"A": "a", "B": "b"}, eq="x", end="z", sep=" ", description="copies the letter before x, then writes z")
