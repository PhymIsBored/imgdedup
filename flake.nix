{
  description = "imgdedup — Multi-path duplicate & text-edited image detector (CLI/TUI)";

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
          scipy
          rich
          textual
          textual-image
          typer
          blake3
        ];

      dlPythonDeps =
        ps: with ps; [
          onnxruntime
          torch
          torchvision
          timm
        ];

      devPythonDeps =
        ps: with ps; [
          pytest
        ];
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          py = pkgs.python3Packages;

          mkImgdedup =
            {
              withDL ? false,
            }:
            py.buildPythonApplication {
              pname = if withDL then "imgdedup-dl" else "imgdedup";
              version = "0.1.0";
              pyproject = true;
              src = ./.;

              build-system = [ py.setuptools ];

              # nixpkgs ships opencv4 without PyPI's opencv-python-headless dist-info name
              pythonRemoveDeps = [ "opencv-python-headless" ];

              dependencies =
                (basePythonDeps py)
                ++ (if withDL then dlPythonDeps py else [ ]);

              nativeCheckInputs = devPythonDeps py;
              checkPhase = ''
                pytest -q
              '';

              meta = {
                description = "Multi-path duplicate and text-edited image detector with CLI and TUI";
                mainProgram = "imgdedup";
              };
            };
        in
        {
          default = mkImgdedup { withDL = false; };
          dl = mkImgdedup { withDL = true; };
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          baseEnv = pkgs.python3.withPackages (
            ps: (basePythonDeps ps) ++ (devPythonDeps ps)
          );
          dlEnv = pkgs.python3.withPackages (
            ps: (basePythonDeps ps) ++ (dlPythonDeps ps) ++ (devPythonDeps ps)
          );
        in
        {
          # Fast local CPU + CLI/TUI shell (no large PyTorch download)
          default = pkgs.mkShell {
            packages = [
              baseEnv
              pkgs.chafa
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              echo "imgdedup devShell (CPU + TUI). Run: python -m imgdedup --help"
              echo "Tip: use 'nix develop .#dl' for PyTorch/DINOv2/ONNX deep-learning verification."
            '';
          };

          # Full shell including PyTorch, timm (DINOv2), and ONNX Runtime
          dl = pkgs.mkShell {
            packages = [
              dlEnv
              pkgs.chafa
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              echo "imgdedup devShell (CPU + Deep Learning: PyTorch/timm/ONNX + TUI)."
            '';
          };
        }
      );
    };
}
