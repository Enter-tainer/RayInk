{
  lib,
  rustPlatform,
}:
let
  cargoToml = builtins.fromTOML (builtins.readFile ../../core/Cargo.toml);
in
rustPlatform.buildRustPackage {
  pname = cargoToml.package.name;
  inherit (cargoToml.package) version;

  src = lib.fileset.toSource {
    root = ../../core;
    fileset = lib.fileset.unions [
      ../../core/Cargo.toml
      ../../core/Cargo.lock
      ../../core/src
    ];
  };

  cargoLock.lockFile = ../../core/Cargo.lock;

  meta = {
    description = cargoToml.package.description;
    homepage = cargoToml.package.repository;
    license = lib.licenses.mit;
    mainProgram = "rayink-core";
  };
}
