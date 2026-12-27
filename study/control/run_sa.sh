set -eu
cd "$(dirname "$0")"
for method in SA-DW-DQN EqualWeight NoScene NoForecast NoDiff eta02 eta08 eta12; do
  for seed in 17 29 43; do
    "${P:-python}" design.py "$method" "$seed"
  done
done
