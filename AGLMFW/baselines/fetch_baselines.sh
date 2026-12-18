#!/usr/bin/env bash
# Download the competing methods' public code into ../../baselines_src/<method>/ (outside version
# control: most of these repositories carry no licence, so they are fetched, not redistributed).
# Sources (checked on 18 Dec 2026):
#   AMGL   github.com/kylejingli/AMGL-IJCAI16      (co-author of the paper)
#   MVGL   github.com/kunzhan/MVGL                 (first author)
#   AWP    github.com/laitian23/AWP                (co-author)
#   LMVSC  github.com/sckangz/LMVSC                (first author)
#   GMC    github.com/cshaowang/gmc                (first author)
#   MFLVC  github.com/SubmissionsIn/MFLVC          (linked from the paper)
#   CoReg, AASC: github.com/youweiliang/Multi-view_Clustering (MIT licence; the authors' own pages
#          are no longer online)
#   Co-training: github.com/areslp/matlab/code_cospectral (a copy of Kumar's original MATLAB code;
#          the author's page is no longer online)
# Usage: ./fetch_baselines.sh        (needs curl and unzip; about 60 MB)
set -eu
cd "$(dirname "$0")"
dest="$(cd ../.. && pwd)/baselines_src"
mkdir -p "$dest"

zip_repo() {  # zip_repo <name> <url>
  local name=$1 url=$2
  if [ -d "$dest/$name" ]; then echo "$name: already present"; return; fi
  local tmp; tmp=$(mktemp -d)
  curl -sSL -A "baseline-fetch/1.0" -o "$tmp/src.zip" "$url"
  unzip -q "$tmp/src.zip" -d "$tmp/x"
  mv "$tmp/x/"* "$dest/$name"
  rm -rf "$tmp"
  echo "$name: $(find "$dest/$name" -type f | wc -l | tr -d ' ') files"
}

zip_repo AMGL    https://github.com/kylejingli/AMGL-IJCAI16/archive/refs/heads/master.zip
zip_repo MVGL    https://github.com/kunzhan/MVGL/archive/refs/heads/master.zip
zip_repo AWP     https://github.com/laitian23/AWP/archive/refs/heads/main.zip
zip_repo LMVSC   https://github.com/sckangz/LMVSC/archive/refs/heads/master.zip
zip_repo GMC     https://github.com/cshaowang/gmc/archive/refs/heads/master.zip
zip_repo MFLVC   https://github.com/SubmissionsIn/MFLVC/archive/refs/heads/main.zip
zip_repo MVC_toolbox https://github.com/youweiliang/Multi-view_Clustering/archive/refs/heads/master.zip

if [ ! -d "$dest/CoTraining" ]; then
  mkdir -p "$dest/CoTraining"
  for f in README.txt spectral_cotraining.m baseline_spectral.m baseline_spectral_onkernel.m constructKernel.m EuDist2.m \
           compute_nmi.m compute_f.m RandIndex.m Contingency.m maxMatrix.m optSigma.m; do
    curl -sSL -A "baseline-fetch/1.0" -o "$dest/CoTraining/$f" \
      "https://raw.githubusercontent.com/areslp/matlab/master/code_cospectral/$f"
  done
  echo "CoTraining: $(ls "$dest/CoTraining" | wc -l | tr -d ' ') files"
fi
