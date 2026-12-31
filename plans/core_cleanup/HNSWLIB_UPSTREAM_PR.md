# hnswlib pull request for the addPoint races

**Status (2026-12-31):** submitted as [nmslib/hnswlib#724](https://github.com/nmslib/hnswlib/pull/724), "Fix data races in concurrent addPoint and updatePoint", against `develop`. Open,
no review yet.

**What was submitted** differs from the first draft below:
- `global` guards the level generator and the entry point; there is no new mutex. `addPointWithLevel` takes it before the element lock, as proposed
  in [#721](https://github.com/nmslib/hnswlib/issues/721).
- `updatePoint` gets the same protection, for the entry point and for its own random generator.
- A new test, `multiThread_insert_test`. ThreadSanitizer gives 5 reports per run on `develop` and none with the change (macOS).

**Left:**
1. Follow the review.
2. When a release contains the fix, drop patches 1 and 2 (`0001-level-generator-lock.patch`, `0002-entry-point-under-lock.patch`) from
   `src/libactionet/vendor/patches/hnswlib/`. Keep them until then.
3. Patch 3 (prefetch bounds) is not part of it: see item 2 of the plan. The comment on #695 is not written yet.

## First plan (2026-12-28; items 1 and 3 are done)

1. Open a pull request with the two race fixes below, **against `develop`**. hnswlib's README asks for that branch.
2. Leave the prefetch fix (our patch 3) out. [#695](https://github.com/nmslib/hnswlib/pull/695) already has the same three loop guards, and
   [#628](https://github.com/nmslib/hnswlib/pull/628) and [#459](https://github.com/nmslib/hnswlib/pull/459) are older attempts. All
   are open. A comment on #695 with our AddressSanitizer result would help: heap-buffer-overflow in `searchBaseLayer` on
   x86-64, inserting 4,000 points with `M = 4` (seen on `master` at `ca42672`).
3. Before submitting: search again for a similar pull request, rebase on `develop`, and add a test. Their CMake has `ENABLE_TSAN`; check
   whether `multiThreadLoad_test` already shows the race with it. If not, adapt `src/libactionet/tests/test_hnsw_insert.cpp`.
4. When a release contains a fix, drop the matching file from `src/libactionet/vendor/patches/hnswlib/`. #628 has been open since
   2025, so keep our patches until then.

## First draft (superseded by the pull request)

This is the form of our patches 1 and 2.

**Title:** Fix data races on the level generator and entry point in addPoint

**Description:**

When several threads call `addPoint`:

1. `getRandomLevel` advances the shared `level_generator_` without a lock. ThreadSanitizer reports a data race. The generator now has
   its own mutex.
2. `addPoint` reads `enterpoint_node_` after it releases `global`, while another thread may write it under `global`. It is now read
   before the release. I found this one by reading the code.

An index built by one thread does not change.

Tested by inserting 4,000 points from several threads (`M = 4`, `ef_construction = 40`) under ThreadSanitizer: `develop` reports two data
races, and this change none.

**Diff**, against `develop` at `b3f1fcc`:

```diff
diff --git a/hnswlib/hnswalg.h b/hnswlib/hnswalg.h
index 684a8eb..eb460e5 100644
--- a/hnswlib/hnswalg.h
+++ b/hnswlib/hnswalg.h
@@ -66,6 +66,7 @@ class HierarchicalNSW : public AlgorithmInterface<dist_t> {
     std::unordered_map<labeltype, tableint> label_lookup_;
 
     std::default_random_engine level_generator_;
+    std::mutex level_generator_lock_;
     std::default_random_engine update_probability_generator_;
 
     mutable std::atomic<long> metric_distance_computations{0};
@@ -226,6 +227,7 @@ class HierarchicalNSW : public AlgorithmInterface<dist_t> {
 
     int getRandomLevel(double reverse_size) {
         std::uniform_real_distribution<double> distribution(0.0, 1.0);
+        std::unique_lock <std::mutex> lock_generator(level_generator_lock_);
         double r = -log(distribution(level_generator_)) * reverse_size;
         return (int) r;
     }
@@ -1327,10 +1329,11 @@ class HierarchicalNSW : public AlgorithmInterface<dist_t> {
 
         std::unique_lock <std::mutex> templock(global);
         int maxlevelcopy = maxlevel_;
-        if (curlevel <= maxlevelcopy)
-            templock.unlock();
+        // Read the entry point before releasing the lock that guards it
         tableint currObj = enterpoint_node_;
         tableint enterpoint_copy = enterpoint_node_;
+        if (curlevel <= maxlevelcopy)
+            templock.unlock();
 
         memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);
 
```
