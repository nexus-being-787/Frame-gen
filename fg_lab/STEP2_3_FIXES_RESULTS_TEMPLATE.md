# Step 2 Fixes + Step 3 Small Fixes — Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **Patch:** `fg_lab/step2_3_fixes.patch`

## 1. Patch, Build & `verify_all.sh`
- `git apply --check fg_lab/step2_3_fixes.patch`: `<PASS / FAIL>`
- `./fg_lab/verify_all.sh` verdict & exit code: `<PASS (0 skipped) / PASS (N skipped) / FAIL>`

## 2. Generated `fg_lab/RESULTS.md` Summary
Paste the top metadata + Summary table from `fg_lab/RESULTS.md`:
```markdown
<paste summary>
```

## 3. Ready for Phase 2?
- [ ] `verify_all.sh` passed with zero unexpected SKIPs
- [ ] Proceed to **Phase 2** (global-motion estimation, motion-compensated scene-cut discrimination, global-motion fallback, dynamic search/prior, temporal flow stabilization)
