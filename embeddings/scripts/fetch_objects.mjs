#!/usr/bin/env node
/**
 * Prefetch remote `object_location` image files referenced by the active
 * CollectionBuilder metadata CSV into the gitignored local cache directory.
 *
 * Usage:
 *   node fetch_objects.mjs           # download missing remote images only
 *   node fetch_objects.mjs --force   # re-download all remote images
 */

import {
  loadConfig,
  loadMetadata,
  resolveObjectFiles,
} from "./lib/object_loader.mjs";

function parseArgs(argv) {
  const force = argv.includes("--force") || argv.includes("--refresh") || argv.includes("-f");
  return { force };
}

async function main() {
  const { force } = parseArgs(process.argv.slice(2));
  const config = loadConfig();

  const { rows: metadataRows, imageRows, skippedRows, nonImageRows } = loadMetadata(
    config.metadataCsv,
    config.filenameField,
    config.objectsCacheDir,
  );

  const remoteCount = imageRows.filter((entry) => entry.isRemote).length;
  const localCount = imageRows.length - remoteCount;

  console.log(
    `Metadata rows: ${metadataRows.length}; image rows selected: ${imageRows.length} ` +
      `(${remoteCount} remote, ${localCount} local); non-image rows filtered: ${nonImageRows}`,
  );

  for (const entry of skippedRows) {
    console.warn(`Warning: skipped ${entry.filename} - ${entry.reason}`);
  }

  if (remoteCount === 0) {
    console.log("No remote object_location URLs found; nothing to fetch.");
    return;
  }

  console.log(
    `${force ? "Refreshing" : "Syncing"} ${remoteCount} remote image(s) into ${config.objectsCacheDir} ` +
      `(concurrency: ${config.fetchConcurrency}) ...`,
  );

  let lastLogged = 0;
  const { failed, stats } = await resolveObjectFiles(imageRows, {
    cacheDir: config.objectsCacheDir,
    force,
    concurrency: config.fetchConcurrency,
    onProgress({ completed, total }) {
      if (completed === total || completed - lastLogged >= 25) {
        lastLogged = completed;
        console.log(`  fetched ${completed}/${total}`);
      }
    },
  });

  for (const entry of failed) {
    console.warn(`Warning: failed ${entry.filename} - ${entry.reason}`);
  }

  console.log(
    `Fetch summary: cached=${stats.cached}, downloaded=${stats.downloaded}, local=${stats.local}, failed=${stats.failed}`,
  );
}

main().catch((error) => {
  console.error(`Fetch failed: ${error.message}`);
  process.exit(1);
});
