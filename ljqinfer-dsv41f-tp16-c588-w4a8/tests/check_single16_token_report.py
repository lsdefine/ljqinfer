"""Check captured TP16 teacher-forced reports; process success is not parity."""
import ast
import re
import sys
from pathlib import Path

def check(line):
    lists = re.findall(r'\[[^\[\]]*\]', line)
    if len(lists) != 2: raise ValueError(f'bad report: {line}')
    ref, got = map(ast.literal_eval, lists)
    if len(ref) != 6 or len(got) != 6: raise ValueError('expected Q6')
    return sum(x == y for x, y in zip(ref, got))

if __name__ == '__main__':
    qa = [s for s in Path(sys.argv[1]).read_text().splitlines() if s.startswith('VERIFY_AB 0 ')]
    story = [s for s in Path(sys.argv[2]).read_text().splitlines() if s.startswith('STORY24 0 ')]
    if len(qa) != 1 or sorted(int(s.split()[2]) for s in story) != [0,6,12,18]:
        raise ValueError('incomplete or duplicate rank-0 windows')
    q = check(qa[0]); windows = [check(s) for s in sorted(story,key=lambda s:int(s.split()[2]))]; print('arithmetic', q, '/6; story', windows, '=', sum(windows), '/24')
    sys.exit(0 if q == 6 and sum(windows) == 24 else 1)
