import pathlib, subprocess

p = pathlib.Path("crates/blackbird-solvers/src/unstructured_rans.rs")
raw = p.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
cur = raw.replace("\r\n", "\n")
head = subprocess.run(
    ["git", "show", "HEAD:crates/blackbird-solvers/src/unstructured_rans.rs"],
    capture_output=True, check=True).stdout.decode("utf-8").replace("\r\n", "\n")

def lines(t): return t.split("\n")
def join(ls): return "\n".join(ls)

# Restore HEAD lines in the given 1-based ranges of the current file.
# Each range is whole-function text; line counts may differ, so do them
# from the bottom up. Anchors are (start line in HEAD, end line in HEAD,
# start line in cur, end line in cur) computed from unique strings below.
curL, headL = lines(cur), lines(head)

def head_range(first, last):
    i = next(i for i, l in enumerate(headL) if first in l)
    j = next(i for i in range(i, len(headL)) if last in headL[i])
    return i, j

def cur_range(first, last):
    i = next(i for i, l in enumerate(curL) if first in l)
    j = next(i for i in range(i, len(curL)) if last in curL[i])
    return i, j

# (head_first, head_last_line_inclusive_match, cur_first, cur_last_line_match)
jobs = [
    # solve head: fn signature .. inlet-flux normaliser block
    ("pub fn solve_unstructured_rans(", "let mass_scale = if inlet_flux > 0.0 {",
     "pub fn solve_unstructured_rans(", "let mass_scale = if inlet_flux > 0.0 {"),
    # solve tail: turbulence call .. end of solve (before VTK export)
    ("        let (k, omega) = advance_turbulence(", "fn export_vtk_legacy(",
     "        advance_turbulence(", "fn export_vtk_legacy("),
    # VTK export whole fn
    ("fn export_vtk_legacy(", "/// S3: 3-grid convergence study",
     "fn export_vtk_legacy(", "/// S3: 3-grid convergence study"),
]
for hf, hl, cf, cl in jobs:
    hi, hj = head_range(hf, hl)
    ci, cj = cur_range(cf, cl)
    if curL[ci:cj] != headL[hi:hj]:
        curL[ci:cj] = headL[hi:hj]
        print("restored", hf[:40], "head lines", hi + 1, "-", hj, "cur", ci + 1, "-", cj)

cur = join(curL)
for needle in ["channel_msh2_text", "block_channel_msh2", "WALL_BLOCK", "body_only",
               "run_block_grid_study", "BlockGridStudyResult"]:
    assert needle in cur, needle
assert "generate_block_channel_msh2" not in cur

p.write_bytes(cur.replace("\n", nl).encode("utf-8"))
print("done; lines:", cur.count("\n"))
