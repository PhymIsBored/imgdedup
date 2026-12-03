{
  description = "imgdedup — Multi-path duplicate & text-edited image detector (CLI/TUI)";

  nixConfig = {
    extra-substituters = [ "https://cache.nixos-cuda.org" ];
    extra-trusted-public-keys = [
      "cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M="
    ];
  };

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;

      basePythonDeps =
        ps: with ps; [
          opencv4
          pillow
          pillow-heif
          pillow-jxl-plugin
          numpy
          rich
          textual
          textual-image
          typer
          blake3
        ];

      ocrPythonDeps =
        ps: with ps; [
          onnxruntime
          rapidocr
          fasttext
        ];

      dlPythonDeps =
        ps: with ps; [
          onnxruntime
          torch
          torchvision
          timm
          safetensors
          tokenizers
          huggingface-hub
        ];

      devPythonDeps =
        ps: with ps; [
          pytest
        ];

      mkCudaPython =
        system:
        let
          pkgsCuda = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
        in
        pkgsCuda.python3.override {
          packageOverrides = _final: prev: {
            # Prebuilt PyTorch CUDA wheels (CUDA 13.2, supports RTX 50-series Blackwell sm_120)
            torch = prev.torch-bin;
            torchvision = prev.torchvision-bin;
            # timm's torch.compile/inductor optimizer tests fail inside the Nix sandbox with CUDA torch
            timm = prev.timm.overridePythonAttrs { doCheck = false; };
          };
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          py = pkgs.python3Packages;

          mkImgdedup =
            {
              withOCR ? false,
              withDL ? false,
              withCuda ? false,
              pySet ? py,
            }:
            pySet.buildPythonApplication {
              pname =
                if withCuda then
                  "imgdedup-dl-cuda"
                else if withDL then
                  "imgdedup-dl"
                else if withOCR then
                  "imgdedup-ocr"
                else
                  "imgdedup";
              version = "0.1.0";
              pyproject = true;
              src = nixpkgs.lib.fileset.toSource {
                root = ./.;
                fileset = nixpkgs.lib.fileset.unions [
                  ./pyproject.toml
                  ./README.md
                  ./src
                  ./tests
                ];
              };

              build-system = [ pySet.setuptools ];

              nativeBuildInputs = [ pkgs.installShellFiles ];

              # nixpkgs ships opencv4 without PyPI's opencv-python-headless dist-info name
              pythonRemoveDeps = [ "opencv-python-headless" ];

              dependencies =
                (basePythonDeps pySet)
                ++ (if (withOCR || withDL || withCuda) then ocrPythonDeps pySet else [ ])
                ++ (if (withDL || withCuda) then dlPythonDeps pySet else [ ]);

              makeWrapperArgs = nixpkgs.lib.optionals withCuda [
                "--prefix"
                "LD_LIBRARY_PATH"
                ":"
                "/run/opengl-driver/lib"
              ];

              postInstall = ''
                export HOME="$TMPDIR"
                export XDG_CACHE_HOME="$TMPDIR/.cache"
                export PYTHONPATH="$out/${pySet.python.sitePackages}''${PYTHONPATH:+:$PYTHONPATH}"
                _bash_comp="$(_IMGDEDUP_COMPLETE=source_bash "$out/bin/imgdedup" | sed '/./,$!d')"
                _fish_comp="$(_IMGDEDUP_COMPLETE=source_fish "$out/bin/imgdedup" | sed '/./,$!d')"
                _zsh_comp="$(
                  _IMGDEDUP_COMPLETE=source_zsh "$out/bin/imgdedup" \
                    | sed '/./,$!d' \
                    | sed 's/^compdef _imgdedup_completion imgdedup$/if [ "$funcstack[1]" = "_imgdedup" ]; then\n  _imgdedup_completion "$@"\nelse\n  compdef _imgdedup_completion imgdedup\nfi/'
                )"
                test -n "$_bash_comp"
                test -n "$_fish_comp"
                test -n "$_zsh_comp"
                installShellCompletion --cmd imgdedup \
                  --bash <(printf '%s\n' "$_bash_comp") \
                  --fish <(printf '%s\n' "$_fish_comp") \
                  --zsh <(printf '%s\n' "$_zsh_comp")
              '';

              nativeCheckInputs = devPythonDeps pySet;
              checkPhase = ''
                export HOME="$TMPDIR"
                export XDG_CACHE_HOME="$TMPDIR/.cache"
                pytest -q
              '';

              meta = {
                description = "Multi-path duplicate and text-edited image detector with CLI and TUI";
                mainProgram = "imgdedup";
              };
            };
        in
        {
          default = mkImgdedup { };
          ocr = mkImgdedup { withOCR = true; };
          dl = mkImgdedup { withDL = true; };
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          dl-cuda = mkImgdedup {
            withDL = true;
            withCuda = true;
            pySet = (mkCudaPython system).pkgs;
          };
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          baseEnv = pkgs.python3.withPackages (
            ps: (basePythonDeps ps) ++ (devPythonDeps ps)
          );
          ocrEnv = pkgs.python3.withPackages (
            ps: (basePythonDeps ps) ++ (ocrPythonDeps ps) ++ (devPythonDeps ps)
          );
          dlEnv = pkgs.python3.withPackages (
            ps: (basePythonDeps ps) ++ (ocrPythonDeps ps) ++ (dlPythonDeps ps) ++ (devPythonDeps ps)
          );
          mkDevCli =
            env:
            pkgs.writeShellScriptBin "imgdedup" ''
              exec "${env}/bin/python" -c "import sys; sys.argv[0] = 'imgdedup'; from imgdedup.cli import app; app()" "$@"
            '';
        in
        {
          # Fast local CPU + CLI/TUI shell (no large PyTorch/OCR download)
          default = pkgs.mkShell {
            packages = [
              baseEnv
              (mkDevCli baseEnv)
              pkgs.chafa
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              echo "imgdedup devShell (CPU + TUI). Run: imgdedup -h"
              echo "Tip: use 'nix develop .#ocr' (CPU OCR), 'nix develop .#dl' (CPU DL+OCR), or 'nix develop .#dl-cuda' (NVIDIA CUDA GPU)."
            '';
          };

          # Lightweight CPU-only OCR shell (RapidOCR + FastText, no PyTorch)
          ocr = pkgs.mkShell {
            packages = [
              ocrEnv
              (mkDevCli ocrEnv)
              pkgs.chafa
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              echo "imgdedup devShell (CPU + OCR: RapidOCR/ONNX + FastText + TUI). Run: imgdedup -h"
            '';
          };

          # Full CPU shell including PyTorch, timm (DINOv2), RapidOCR, FastText, and Hayai OCR deps
          dl = pkgs.mkShell {
            packages = [
              dlEnv
              (mkDevCli dlEnv)
              pkgs.chafa
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              echo "imgdedup devShell (CPU + Deep Learning + OCR + TUI). Run: imgdedup -h"
            '';
          };
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") (
          let
            cudaPy = mkCudaPython system;
            dlCudaEnv = cudaPy.withPackages (
              ps: (basePythonDeps ps) ++ (ocrPythonDeps ps) ++ (dlPythonDeps ps) ++ (devPythonDeps ps)
            );
          in
          {
            # NVIDIA CUDA GPU shell (PyTorch CUDA 13.2 wheel — supports RTX 50-series Blackwell)
            dl-cuda = pkgs.mkShell {
              packages = [
                dlCudaEnv
                (mkDevCli dlCudaEnv)
                pkgs.chafa
              ];
              shellHook = ''
                export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
                if [ -d /run/opengl-driver/lib ]; then
                  export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                fi
                echo "imgdedup devShell (NVIDIA CUDA GPU + Deep Learning + OCR + TUI). Run: imgdedup -h"
              '';
            };
          }
        )
      );
    };
}
