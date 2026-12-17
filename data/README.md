# Local NSL23 pilot

Keep the 216 source clips in raw/NSL23_subset. The project uses the relative paths and SHA-256 hashes in ../docs/pilot_inventory.csv. Generated splits/label_map.csv records the original spelling and canonical letter for each clip. splits/split.csv adds five frames per clip and four rotation columns. frames/ contains cached arrays. Use the cache column to locate the exact file. The upright suffix marks phone recordings with a corrected display orientation. Initial diagnostic caches are ignored.
