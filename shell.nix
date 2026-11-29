{
  pkgs ? import <nixpkgs> { },
}:
let
  python = pkgs.python3;
in
pkgs.mkShell {
  packages = with pkgs; [
    python
    uv
    fzf
    ffmpeg
  ];

  shellHook = ''
    if uv sync --python ${pkgs.lib.getExe python}; then
      source .venv/bin/activate
    fi
  '';
}
