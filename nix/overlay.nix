final: _prev: {
  rayink-core = final.callPackage ./pkgs/rayink-core.nix { };
  rayink = final.callPackage ./pkgs/rayink.nix { };
}
