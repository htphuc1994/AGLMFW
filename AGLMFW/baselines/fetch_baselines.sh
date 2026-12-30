#!/usr/bin/env bash
# Download the competing methods' public code into ../../baselines_src/<method>/ (outside version
# control: most of these repositories carry no licence, so they are fetched, not redistributed).
# Sources, each at the commit that we ran (the latest one on 18 Dec 2026):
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

zip_repo() {  # zip_repo <name> <owner/repository> <commit>
  local name=$1 url=https://github.com/$2/archive/$3.zip
  if [ -d "$dest/$name" ]; then echo "$name: already present"; return; fi
  local tmp; tmp=$(mktemp -d)
  curl -fsSL -A "baseline-fetch/1.0" -o "$tmp/src.zip" "$url"
  unzip -q "$tmp/src.zip" -d "$tmp/x"
  mv "$tmp/x/"* "$dest/$name"
  rm -rf "$tmp"
  echo "$name: $(find "$dest/$name" -type f | wc -l | tr -d ' ') files"
}

zip_repo AMGL    kylejingli/AMGL-IJCAI16 31ee1e1302708a661d2bbcb652d1a0489827bc4e
zip_repo MVGL    kunzhan/MVGL 54fc42b10099f3664b1281b118ad0b16e5a116d7
zip_repo AWP     laitian23/AWP 7ef3d24dbc856a976fa58ffedd5b2e494fd0788e
zip_repo LMVSC   sckangz/LMVSC 71311ed21c710018e5eb796e5ddcd69f4b51af63
zip_repo GMC     cshaowang/gmc bceab2fe2c3c9aab0d5bf2dcce2ee255a53560c9
zip_repo MFLVC   SubmissionsIn/MFLVC e13ded7a540bcd3c01800bb438ec06b1a3906b90
zip_repo MVC_toolbox youweiliang/Multi-view_Clustering 838536e3118c19782358b2550bbee6119baa90bd

if [ ! -d "$dest/CoTraining" ]; then
  mkdir -p "$dest/CoTraining"
  for f in README.txt spectral_cotraining.m baseline_spectral.m baseline_spectral_onkernel.m constructKernel.m EuDist2.m \
           compute_nmi.m compute_f.m RandIndex.m Contingency.m maxMatrix.m optSigma.m; do
    curl -fsSL -A "baseline-fetch/1.0" -o "$dest/CoTraining/$f" \
      "https://raw.githubusercontent.com/areslp/matlab/d41f05367eabe0970a7ee3b4107b49c3f65cc980/code_cospectral/$f"
  done
  echo "CoTraining: $(ls "$dest/CoTraining" | wc -l | tr -d ' ') files"
fi
