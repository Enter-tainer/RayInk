{
  lib,
  stdenv,
  python3Packages,
  rayink-core,
}:
let
  pyproject = builtins.fromTOML (builtins.readFile ../../pyproject.toml);
in
python3Packages.buildPythonApplication {
  pname = pyproject.project.name;
  inherit (pyproject.project) version;
  pyproject = true;

  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../pyproject.toml
      ../../README.md
      ../../LICENSE
      ../../rayink
    ];
  };

  build-system = with python3Packages; [ setuptools ];

  dependencies = with python3Packages; [
    numpy
    pillow
  ];

  makeWrapperArgs = [
    "--set-default"
    "RAYINK_CORE_BIN"
    (lib.getExe rayink-core)
    "--set-default"
    "RAYINK_CORE_LIB"
    "${rayink-core}/lib/librayink_core${stdenv.hostPlatform.extensions.sharedLibrary}"
    "--set-default"
    "RAYINK_VGPU_BIN"
    (lib.getExe' rayink-core "vgpu")
    "--set-default"
    "RAYINK_GPUGEN_BIN"
    (lib.getExe' rayink-core "gpugen")
  ];

  pythonImportsCheck = [ "rayink.__main__" ];

  meta = {
    description = pyproject.project.description;
    homepage = "https://github.com/rvalue/RayInk";
    license = lib.licenses.mit;
    mainProgram = "rayink";
  };
}
