# Contributing to Rope

Thank you for helping. Rope is a Rust and C/CUDA engine that makes AI pictures on ordinary laptops. This file tells you how to send a change.

## What helps most

- **Tests on your laptop.** Run Rope, write down the plan time and the real time, and open an issue with the numbers. Give the laptop's processor, RAM, graphics card and operating system. Do not give your name or your computer's network name.
- **Bug reports.** Say what you did, what you expected and what you saw. Add the full error text and a screenshot.
- **Fixes and new parts.** Follow the rules below.

## The rules: fix by adding, never by removing

Rope's engine and architecture work and are measured. You can make them better. You must not make them smaller. A change that looks like a clean-up can break something that you cannot test on your laptop.

1. Do not delete a file, a folder, a function, a test, a check or a feature.
2. Do not delete a line of code. If a line must change, keep the old line as a comment above the new line, with the reason:
   ```rust
   // was: let n = a * b;  (overflow on 32-bit sizes)
   let n = a.checked_mul(b).expect("size overflow");
   ```
3. Do not rename or move a file, a folder, a function or a command.
4. Do not remove a part of the architecture: the probe, the catalog, the planner, `rope serve`, one child process per picture, the engine or its kernels. You can add a new part beside them.
5. Do not change the existing numbers in `catalog/models.json` (sizes, SHA-256 values, speed calibration). You can add a new model entry.
6. Do not add or remove dependencies. The Rust engine has zero external crates. This is on purpose.
7. Do not make a failing test pass by changing or removing the test. Fix the code that the test checks.
8. A fix must not break the processor-only path, the NVIDIA path, 4 GB laptops or the other models.

If your change breaks one of these rules, the maintainer will ask you to change it.

## How to send a change

1. Fork the repository, then make a branch from `main`. Use one branch for each fix, for example `fix/your-name/short-name`.
2. Make the change by adding code: a guard, a check, a new case, a new function or a new file.
3. Add a test that fails before your fix and passes after it.
4. Run the checks below. All of them must pass.
5. Commit with a clear message. Push your branch to your fork.
6. Open a pull request into `main`. Say what the bug was, which files you changed and which test proves the fix.
7. The maintainer reviews it. If the maintainer asks for changes, add commits to the same branch.

Only the maintainer merges pull requests and pushes to `main`.

## Checks to run

```
cd engine
cargo test --release
```

Then build and run the self-test:

```
powershell -File engine\build.ps1        # Windows
bash engine/build-linux.sh               # Ubuntu 22.04+, builds in Docker
rope selftest                            # the rope program that the build made
```

Also run each `bench/tools/check_*.py` script that applies to the code you changed. Most of them need the models on disk. For the browser app:

```
cd app
npm install
npm run build
```

## Privacy

- Do not put your name, your user name, your email or your computer's network name in a file, a commit or a pull request. Use a number for a laptop, for example "Laptop 10".
- Do not commit report folders or screenshots that show a user name or a path.

## Where things are

| Folder | Contents |
|---|---|
| `engine/` | Rust (`rust/`), C and CUDA (`src/`): the probe, planner, engine and kernels |
| `app/` | the browser app (its look follows the website: `app/src/theme-paper.css`) |
| `catalog/models.json` | the 17 models: files, sizes, SHA-256, licences |
| `installer/` | the setup and uninstall scripts |
| `bench/tools/check_*.py` | the maintainer's checks |
| `docs/HTTP_API.md` | the local HTTP API |
| `site/` | the website |

Not supported yet: macOS, video models and text models. A port or a new model family is welcome as new code beside the existing code.

By contributing, you agree that your work uses the project's MIT licence.
