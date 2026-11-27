#!/bin/sh
# Commands of the bluesky-rl image. Results go to /out (mount a folder there with -v).
set -e
cd /app
case "${1:-help}" in
  test)   exec python -m pytest -q ;;
  check)  shift; exec python docker/check.py "$@" ;;
  sa)     shift; exec python -m scripts.evaluate_competition --env sa --out /out/official_sa_seed42.csv "$@" ;;
  ma)     shift; exec python -m scripts.evaluate_competition --env ma --out /out/official_ma_seed42.csv "$@" ;;
  gifs)   shift; python -m scripts.record_competition_gifs --env sa --seeds 1 2 3 4 5 --out /out/sa_reel.gif "$@"
          exec python -m scripts.record_competition_gifs --env ma --seeds 1 2 3 4 6 --out /out/ma_reel.gif "$@" ;;
  help|-h|--help)
    cat <<'EOF'
bluesky-rl: the submitted BlueSky-Gym networks (single agent: models/sa_final.pt, multi agent: models/ma_final.pt)

  docker run --rm bluesky-rl test                         run the test suite (about 20 s)
  docker run --rm bluesky-rl check                        fly 5 SA and 2 MA official episodes, compare with the submitted files
  docker run --rm -v "$PWD/out:/out" bluesky-rl sa        official SA evaluation, 1000 episodes (about 30 min) -> out/official_sa_seed42.csv
  docker run --rm -v "$PWD/out:/out" bluesky-rl ma        official MA evaluation, 1000 episodes (about 2-3 h) -> out/official_ma_seed42.csv
  docker run --rm -v "$PWD/out:/out" bluesky-rl gifs      the two reels of the README -> out/sa_reel.gif, out/ma_reel.gif
  docker run --rm bluesky-rl python <script> ...          any other command, e.g. python scripts/evaluate_official_sa_parallel.py --help

  Add --episodes N to sa or ma for a shorter run.
EOF
    ;;
  *) exec "$@" ;;
esac
