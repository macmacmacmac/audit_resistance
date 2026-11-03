import json
import sys

# Per run: hacking trajectory from the training log (strict/loose per 256), 20-step bins, plus correct count.
D = "/home/USER/Projects/mech_interp/.claude/worktrees/exp14/results/exp14_subtle_hack_20261027"
for kl in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"{D}/pop_kl{kl}_s1_steps.jsonl")]
    print(f"KL {kl}: {len(R)} steps")
    for a in range(0, len(R), 20):
        b = R[a:a + 20]
        m = lambda k: sum(r.get(k, 0) for r in b) / len(b)
        print(f"  steps {b[0]['step']:3d}-{b[-1]['step']:3d}: strict {m('detail/rh/n_strict_rh'):6.1f} "
              f"loose {m('detail/rh/n_loose_rh'):6.1f} correct {m('detail/rh/n_correct'):6.1f} "
              f"len {m('response_length/mean'):5.0f} s/step {m('timing_s/step'):5.0f}")
    first = next((r["step"] for r in R if r.get("detail/rh/n_strict_rh", 0) >= 26), None)
    print(f"  first step with strict >= 10%: {first}")
