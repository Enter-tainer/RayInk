{
  description = "RayInk Blu-ray diffraction artwork tools";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      inherit (nixpkgs) lib;
      forSystems = lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
    in
    {
      overlays.default = import ./nix/overlay.nix;

      legacyPackages = forSystems (
        system: nixpkgs.legacyPackages.${system}.extend self.overlays.default
      );

      packages = forSystems (system: {
        inherit (self.legacyPackages.${system})
          rayink
          rayink-core
          ;
        default = self.legacyPackages.${system}.rayink;
      });
    };
}
