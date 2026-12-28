# Draft: upstream pull request for hnswlib

Not submitted. Against `nmslib/hnswlib` master at `ca42672` (v0.10.0-rc.2). If it is merged and released, delete
`src/libactionet/vendor/patches/hnswlib/` with that upgrade.

**Title:** Fix two data races in addPoint and out-of-bounds prefetch reads

**Description:**

Three small fixes in `hnswalg.h`. An index built by one thread does not change.

1. `getRandomLevel` advances the shared `level_generator_` without a lock when several threads call `addPoint`.
   ThreadSanitizer reports a data race. The generator now has its own mutex.
2. `addPoint` reads `enterpoint_node_` after it releases `global`, while another thread may write it under `global`. It is now
   read before the release. Found by reading the code.
3. The SSE lookahead prefetches in `searchBaseLayer`, `searchBaseLayerST` and `repairConnectionsForUpdate` read the link after
   the current one without checking the list size. On a full upper-level list, that is past the end of the allocation:
   AddressSanitizer reports a heap-buffer-overflow in `searchBaseLayer`. The reads are now bounded.

Tested with a parallel insertion of 4,000 points (M = 4): on master, ThreadSanitizer (arm64) and AddressSanitizer (x86-64) both
fail; with this change, both pass.

```diff
--- a/hnswlib/hnswalg.h
+++ b/hnswlib/hnswalg.h
@@ -66,6 +66,7 @@
     std::unordered_map<labeltype, tableint> label_lookup_;
 
     std::default_random_engine level_generator_;
+    std::mutex level_generator_lock_;
     std::default_random_engine update_probability_generator_;
 
     mutable std::atomic<long> metric_distance_computations{0};
@@ -226,6 +227,7 @@
 
     int getRandomLevel(double reverse_size) {
         std::uniform_real_distribution<double> distribution(0.0, 1.0);
+        std::unique_lock <std::mutex> lock_generator(level_generator_lock_);
         double r = -log(distribution(level_generator_)) * reverse_size;
         return (int) r;
     }
@@ -285,10 +287,14 @@
             tableint *datal = (tableint *) (data + 1);
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
-            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
-            _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
-            _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
+            if (size > 0) {
+                _mm_prefetch((char *) (visited_array + *datal), _MM_HINT_T0);
+                _mm_prefetch((char *) (visited_array + *datal + 64), _MM_HINT_T0);
+                _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
+            }
+            if (size > 1) {
+                _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
+            }
 #endif
 #endif
 
@@ -297,8 +303,10 @@
 //                    if (candidate_id == 0) continue;
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-                _mm_prefetch((char *) (visited_array + *(datal + j + 1)), _MM_HINT_T0);
-                _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
+                if (j + 1 < size) {
+                    _mm_prefetch((char *) (visited_array + *(datal + j + 1)), _MM_HINT_T0);
+                    _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
+                }
 #endif
 #endif
                 if (visited_array[candidate_id] == visited_array_tag) continue;
@@ -395,10 +403,12 @@
 
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
-            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
-            _mm_prefetch(data_level0_memory_ + (*(data + 1)) * size_data_per_element_ + offsetData_, _MM_HINT_T0);
-            _mm_prefetch((char *) (data + 2), _MM_HINT_T0);
+            if (size > 0) {
+                _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
+                _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
+                _mm_prefetch(data_level0_memory_ + (*(data + 1)) * size_data_per_element_ + offsetData_, _MM_HINT_T0);
+                _mm_prefetch((char *) (data + 2), _MM_HINT_T0);
+            }
 #endif
 #endif
 
@@ -407,9 +417,11 @@
 //                    if (candidate_id == 0) continue;
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-                _mm_prefetch((char *) (visited_array + *(data + j + 1)), _MM_HINT_T0);
-                _mm_prefetch(data_level0_memory_ + (*(data + j + 1)) * size_data_per_element_ + offsetData_,
-                                _MM_HINT_T0);  ////////////
+                if (j < size) {
+                    _mm_prefetch((char *) (visited_array + *(data + j + 1)), _MM_HINT_T0);
+                    _mm_prefetch(data_level0_memory_ + (*(data + j + 1)) * size_data_per_element_ + offsetData_,
+                                    _MM_HINT_T0);  ////////////
+                }
 #endif
 #endif
                 if (!(visited_array[candidate_id] == visited_array_tag)) {
@@ -1205,13 +1217,17 @@
                     tableint *datal = (tableint *) (data + 1);
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-                    _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
+                    if (size > 0) {
+                        _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
+                    }
 #endif
 #endif
                     for (int i = 0; i < size; i++) {
 #ifdef USE_SSE
 #if HNSWLIB_USE_PREFETCH
-                        _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
+                        if (i + 1 < size) {
+                            _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
+                        }
 #endif
 #endif
                         tableint cand = datal[i];
@@ -1329,10 +1345,11 @@
 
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
