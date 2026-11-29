{
  pkgs ? import <nixpkgs> { },
}:
let
  python = pkgs.python3;
in
pkgs.mkShell {
  packages = with pkgs; [
    python # duh.
    uv # python dependencies
    fzf # terminal chooser with live preview
    ffmpeg # video swiss army knife
    timg # terminal image viewer
  ];

  shellHook = ''
    if uv sync --python ${pkgs.lib.getExe python}; then
      source .venv/bin/activate
    fi
  '';
}
