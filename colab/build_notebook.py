"""colab/CENG463_colab.ipynb dosyasını üretir ve doğrular.

Çalıştırma (proje kökünden):  python colab/build_notebook.py

Notebook elle değil bu script'le düzenlenir; değişiklikten sonra script'i tekrar
çalıştırın. Çıktı nbformat 4.5 JSON'udur; script sonunda `json.load` ile okunup
yapısı kontrol edilir (nbformat paketi kuruluysa ayrıca şema doğrulaması yapılır).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "CENG463_colab.ipynb"

# Public GitHub reposu. Boş bırakılırsa notebook zip yükleme yoluna düşer.
GITHUB_USER = "ibrahimerdemtaban"
REPO_NAME = "CENG463_TakeHomeMT2026"
REPO_BRANCH = "main"

# Her soru için çalıştırılacak script'ler (sırayla). Boş liste: src/qN_*.py dosyaları
# alfabetik sırayla çalışır (_common / _utils ile biten yardımcılar hariç).
QN_SCRIPTS = {
    "q1": ["src/q1_bank.py"],
    "q2": ["src/q2_bank.py"],
    "q3": ["src/q3_housing.py"],
    "q4": ["src/q4_bank.py"],
    "q5": ["src/q5_bank.py"],
}
ENABLED = {"q1", "q2", "q3", "q4", "q5"}  # notebook'ta yorum satırı OLMADAN çalışacak sorular
QN_NOTES = {  # soru hücresinin markdown'ına eklenen kısa not
    "q3": " Not: Q3 Colab'da ~10–15 dk sürebilir (random forest tuning + learning curve; yerelde ~2–3 dk).",
    "q4": (" Not: Q4 Colab'da uzun sürer, tahminen ~1.5–2 saat (DT ızgarası 288×5 fit, 64 random forest fit'i × 500 "
           "ağaç, 75 boosting fit'i × 500 estimator, permutation importance; yerelde 12 çekirdekte ~20–23 dk). "
           "İki hücreye bölündü: önce `--stages a,b,c`, sonra `--stages d,e` (d,e önceki aşamaların tablolarını okur; "
           "oturum koparsa yalnız kalan hücreyi yeniden çalıştırın). Süre ölçümleri `results/timing/` altına "
           "yazılır (manifest dışı)."),
    "q5": (" Not: Colab'da `--no-freeze` ile çalışır: (a)–(d) yeniden hesaplanır, ama seçim yalnız karşılaştırma için "
           "`results/q5_colab_selection.json`'a yazılır; bağlayıcı dondurma dosyası repodaki `results/q5_frozen.json`'dır "
           "(üzerine yazılmaz). Süreye bağlı seçim tabloları `results/timing/` altına yazılır (manifest dışı)."),
}
# Bir sorunun script'ini birden fazla hücrede, aşama aşama çalıştırmak için argüman listeleri
QN_STAGE_SPLITS = {
    "q4": [["--stages", "a,b,c"], ["--stages", "d,e"]],
    "q5": [["--no-freeze"]],
}

QUESTIONS = [
    ("q1", "Q1 — Data preparation & leakage"),
    ("q2", "Q2 — Classification"),
    ("q3", "Q3 — Regression"),
    ("q4", "Q4 — Trees & ensembles"),
    ("q5", "Q5 — Robustness & model selection"),
]

cells: list[dict] = []


def _lines(text: str) -> list[str]:
    text = textwrap.dedent(text).strip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str) -> None:
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    })


# --------------------------------------------------------------------- hücreler
md("""
    # CENG463 Take-Home Midterm — Colab runner

    Bu notebook projedeki script'leri Google Colab'da çalıştırır ve sonuçları yerel
    (local) çalıştırmayla karşılaştırmak üzere indirir.

    **Sıra:** 1 → 2 → 3 → 4 → 5 → (Q1–Q5) → 6. Hücreleri yukarıdan aşağı çalıştırın.

    **Süre:** Q1–Q5 tam koşusu Colab'ın 2 çekirdeğinde tahminen **~2.5–3 saat** sürer (en uzunu Q4, ~1.5–2 saat).
    Tarayıcı sekmesini açık tutun; Colab boşta kalan ya da uzun süren oturumları koparabilir. Oturum koparsa
    1. hücreyi tekrar çalıştırıp kalan soru hücrelerinden devam edin (3. temizlik hücresini atlayın).

    - Tüm script'ler `run_py("src/...py")` ile ayrı süreçte (`python`) çalışır; çıktı hücrede görünür,
      script hata verirse (exit code != 0) hücre de hata ile durur. Tablolar `results/tables/`,
      figürler `results/figures/` altına yazılır.
    - Runtime yeniden başlatılırsa (restart) **önce 1. hücreyi tekrar çalıştırın**: proje
      diskte durduğu için zip tekrar istenmez, sadece proje klasörüne geri geçilir.
""")

md("""
    ## 1. Kurulum: projeyi getir (git clone ya da zip yükleme)

    - `GITHUB_USER` doluysa public repo `git clone` ile alınır. Klon zaten varsa
      `git fetch --depth 1 origin <branch>` + `git reset --hard FETCH_HEAD` + `git clean -fd results/`
      ile repodaki son hale getirilir (Colab kopyasındaki değişiklikler atılır; hücre tekrar
      çalıştırılabilir).
    - `GITHUB_USER` boşsa (yedek yol) proje zip'ini yüklemeniz istenir (`files.upload`). Zip'te
      `.venv/` olmamalı (olsa da açılırken atlanır). Proje kökü (`requirements.txt` + `src/data.py`)
      zip içinde herhangi bir derinlikte olabilir. Daha önce yüklenmiş zip tekrar sorulmaz;
      yeniden yüklemek için `FORCE_REUPLOAD = True`.
""")

code(r'''
    import io, os, sys, shutil, subprocess, zipfile
    from pathlib import Path

    GITHUB_USER = "__GITHUB_USER__"   # boş "" ise zip yükleme yoluna düşülür
    REPO_NAME = "__REPO_NAME__"
    REPO_BRANCH = "__REPO_BRANCH__"
    REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}.git" if GITHUB_USER else ""
    FORCE_REUPLOAD = False  # True: önceki zip içeriğini silip yeniden yükle

    IN_COLAB = "google.colab" in sys.modules
    BASE = Path("/content") if IN_COLAB else Path.cwd()
    PROJECT_PARENT = BASE / "ceng463"
    SKIP_PARTS = {".venv", "venv", "__pycache__", ".ipynb_checkpoints", ".git"}


    def is_project_root(p):
        return (p / "requirements.txt").exists() and (p / "src" / "data.py").exists()


    def find_project_root(start):
        if not start.exists():
            return None
        for req in sorted(start.rglob("requirements.txt"), key=lambda q: len(q.parts)):
            if is_project_root(req.parent):
                return req.parent
        return None


    def extract_zip(data, dest):
        """Zip'i açar; .venv vb. atlanır, Windows'un `\\` ayırıcıları düzeltilir."""
        n = 0
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p not in ("", ".")]
                if info.is_dir() or not parts or ".." in parts or set(parts) & SKIP_PARTS:
                    continue
                out = dest.joinpath(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(info))
                n += 1
        return n


    PROJECT_ROOT = None
    if not IN_COLAB:  # yerel Jupyter'da açıldıysa (notebook colab/ altında): yerel projeyi kullan
        PROJECT_ROOT = next((p for p in (Path.cwd(), Path.cwd().parent) if is_project_root(p)), None)

    if PROJECT_ROOT is None and REPO_URL:
        target = PROJECT_PARENT / REPO_NAME

        def git(*args):
            r = subprocess.run(["git", "-C", str(target), *args], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"git {' '.join(args)} başarısız:\n{r.stderr}")
            return r.stdout.strip()

        if (target / ".git").exists():
            # Colab kopyası atılabilir: her çalıştırmada repodaki son hale getir.
            git("fetch", "--depth", "1", "origin", REPO_BRANCH)
            git("reset", "--hard", "FETCH_HEAD")
            git("clean", "-fd", "results/")
        else:
            shutil.rmtree(target, ignore_errors=True)  # yarım kalmış klon
            PROJECT_PARENT.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH,
                                REPO_URL, str(target)], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"git clone başarısız (repo public mi, branch doğru mu?):\n{r.stderr}")
        print("Repo:", REPO_URL, "|", git("log", "-1", "--format=commit %h  %cd  %s"))
        PROJECT_ROOT = target

    if PROJECT_ROOT is None:  # yedek yol: zip yükleme
        if FORCE_REUPLOAD and PROJECT_PARENT.exists():
            shutil.rmtree(PROJECT_PARENT)
        PROJECT_ROOT = find_project_root(PROJECT_PARENT)
        if PROJECT_ROOT is None:
            if not IN_COLAB:
                raise RuntimeError("Proje kökü bulunamadı; notebook'u proje içinden açın.")
            from google.colab import files
            print("Proje zip'ini seçin (ör. CENG463_project.zip) ...")
            uploaded = files.upload()
            PROJECT_PARENT.mkdir(parents=True, exist_ok=True)
            for name, data in uploaded.items():
                if name.lower().endswith(".zip"):
                    print(f"{name}: {extract_zip(data, PROJECT_PARENT)} dosya açıldı")
                Path(name).unlink(missing_ok=True)  # upload'un cwd'ye yazdığı kopya
            PROJECT_ROOT = find_project_root(PROJECT_PARENT)
        if PROJECT_ROOT is None:
            raise RuntimeError("Zip içinde requirements.txt + src/data.py bulunamadı.")

    os.chdir(PROJECT_ROOT)


    def run_py(path, *args):
        """`python <path>` çalıştırır, çıktıyı hücrede gösterir; exit code != 0 ise hata verir."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"script bulunamadı: {path.as_posix()}")
        cmd = " ".join([f'python "{path.as_posix()}"', *(f'"{a}"' for a in args)])
        print(f">>> {cmd}")
        ip = get_ipython()
        ip.user_ns["_exit_code"] = 0
        ip.system(cmd)
        rc = ip.user_ns.get("_exit_code", 0)
        if rc:
            raise RuntimeError(f"{path.as_posix()} hata ile bitti (exit code {rc}).")


    print("Proje kökü:", Path.cwd())
    print("src/:", sorted(p.name for p in Path("src").glob("*.py")))
''')

md("""
    ## 2. Python sürümü ve paketler

    `requirements.txt` kurulur. Kurulum Colab'ın hazır numpy/pandas/scipy/scikit-learn
    sürümlerini değiştirirse aşağıda **uyarı** çıkar: bu durumda *Runtime → Restart session*
    yapın, sonra **1. hücreyi** tekrar çalıştırın (bu hücreyi tekrar çalıştırmak zararsızdır;
    sürümler zaten uyuyorsa uyarı çıkmaz).
""")

code("""
    !python --version
""")

code(r'''
    import json

    CHECK = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "ucimlrepo"]
    KERNEL_MODULES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
                      "sklearn": "scikit-learn", "matplotlib": "matplotlib", "seaborn": "seaborn"}


    def installed_versions():
        """`python` komutunun (script'leri çalıştıran yorumlayıcı) gördüğü sürümler."""
        code = ("import json, importlib.metadata as m\n"
                "out = {}\n"
                f"for p in {CHECK!r}:\n"
                "    try: out[p] = m.version(p)\n"
                "    except m.PackageNotFoundError: out[p] = None\n"
                "print(json.dumps(out))")
        python = shutil.which("python") or sys.executable  # `!python` ile aynı PATH çözümlemesi
        r = subprocess.run([python, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout)


    before = installed_versions()
    !python -m pip install -q -r requirements.txt
    if get_ipython().user_ns.get("_exit_code"):
        raise RuntimeError("pip install başarısız; yukarıdaki çıktıya bakın.")
    after = installed_versions()

    print(f"{'paket':<14} {'önce':<12} {'sonra':<12}")
    for p in CHECK:
        flag = "  <-- değişti" if before[p] != after[p] else ""
        print(f"{p:<14} {str(before[p]):<12} {str(after[p]):<12}{flag}")

    changed = [p for p in CHECK if before[p] != after[p] and before[p] is not None]
    # Kernel'de zaten import edilmiş (bellekteki) eski sürümler
    stale = [pkg for mod, pkg in KERNEL_MODULES.items()
             if mod in sys.modules and getattr(sys.modules[mod], "__version__", None) != after[pkg]]

    if changed or stale:
        print("\n" + "!" * 72)
        print("UYARI: Colab'ın hazır paket sürümleri değişti:", ", ".join(sorted(set(changed + stale))))
        print("Runtime -> Restart session yapın, sonra 1. hücreyi tekrar çalıştırın.")
        print("(!python ile çalışan script'ler yeni sürümleri zaten kullanır; restart, kernel'de")
        print(" bellekte kalan eski sürümlerle karışıklığı önlemek içindir.)")
        print("!" * 72)
    else:
        print("\nPaket sürümleri requirements.txt ile uyumlu; restart gerekmiyor.")

    import platform
    if not platform.python_version().startswith("3.13"):
        print(f"NOT: Colab Python {platform.python_version()}; yerel ortam 3.13.6.")
''')

md("""
    ## 3. Eski sonuçları temizle (önerilir)

    Repo ya da zip içinden gelen `results/` klasörü **yerelde** üretilmiş tablolar içerebilir.
    Karşılaştırmanın anlamlı olması için Colab'da her şeyin baştan üretilmesi gerekir; bu hücre
    `results/tables`, `results/figures`, `results/timing` ve `results/*.json` dosyalarını siler (yalnızca Colab kopyasında;
    repo akışında 1. hücre her çalıştırmada repodaki hali geri getirir). **Korunanlar** (Q5 dondurma ve tek final test
    kaydı; silinirse `q5_test.py --reproduce` çalışamaz): `results/q5_frozen.json`, `results/q5_thresholds_exact.json`,
    `results/q5_test_DONE.json`, `results/runtime_q5_test.json`, `results/tables/q5_test_*`, `results/figures/q5_test_*`.

    Ham veri (`data/raw/`):
    - **Repo (clone) akışı:** `data/raw/` `.gitignore`'da olduğu için klonda yoktur; script'ler datasetleri
      kaynaktan (UCI `ucimlrepo`, Géron CSV) yeniden indirir.
    - **Zip akışı:** zip'e `data/raw/` konduysa o önbellek kullanılır (yerelle birebir aynı veri).
    - `REFRESH_DATA = True` önbelleği her iki akışta da siler ve yeniden indirmeyi zorlar.

    Her iki durumda da ham verinin yerelle aynı olup olmadığı manifest'te (hash) ayrıca kontrol edilir.
""")

code(r'''
    CLEAN_RESULTS = True
    REFRESH_DATA = False

    if not IN_COLAB:
        print("Colab dışında çalışıyor: yerel results/ ve data/raw korunuyor, temizlik atlandı.")
    else:
        if CLEAN_RESULTS:
            KEEP = ([Path("results") / n for n in ("q5_frozen.json", "q5_thresholds_exact.json",
                                                   "q5_test_DONE.json", "runtime_q5_test.json")]
                    + sorted(Path("results/tables").glob("q5_test_*"))
                    + sorted(Path("results/figures").glob("q5_test_*")))
            kept = {p: p.read_bytes() for p in KEEP if p.exists()}
            for sub in ("tables", "figures", "timing"):
                shutil.rmtree(Path("results") / sub, ignore_errors=True)
            for p in Path("results").glob("*.json"):
                p.unlink()
            for p, data in kept.items():  # Q5 dondurma + final test kaydı geri yazılır
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            print(f"results/ temizlendi; korunan Q5 dosyaları: {len(kept)}")
        if REFRESH_DATA:
            shutil.rmtree(Path("data") / "raw", ignore_errors=True)
            print("data/raw silindi; datasetler yeniden indirilecek.")
''')

md("""
    ## 4. Ortam raporu (hardware/software environment)

    Python, OS, CPU, RAM, GPU, paket sürümleri ve BLAS bilgisi `results/env_colab.json` dosyasına yazılır.
    Bu dosya çalışmanın donanım ve yazılım bilgisini kaydeder.
""")

code("""
    run_py("src/env_report.py")
""")

md("""
    ## 5. Faz 1 — Veri hazırlığı ve EDA

    İki dataset (Bank Marketing, California Housing) yüklenir, SEED=42 ile 70/15/15 split yapılır,
    audit tabloları ve figürler üretilir.
""")

code("""
    run_py("src/phase1_eda.py")
""")

md("""
    ## Yardımcı: soru script'lerini çalıştırma

    `run_scripts("q1")` → `QN_SCRIPTS["q1"]` listesindeki script'leri sırayla çalıştırır. Liste boşsa
    `src/q1_*.py` dosyaları alfabetik sırayla çalışır (`_common` / `_utils` ile biten yardımcı modüller
    hariç). Çıktı hücrede görünür; script bulunamazsa ya da hata verirse durur.
""")

code(r'''
    QN_SCRIPTS = __QN_SCRIPTS__
    HELPER_SUFFIXES = ("_common", "_utils")


    def run_scripts(prefix, *args):
        """args (ör. "--stages", "a,b,c") her script'e aynen geçirilir."""
        listed = QN_SCRIPTS.get(prefix, [])
        if listed:
            scripts = [Path(s) for s in listed]
            missing = [s.as_posix() for s in scripts if not s.exists()]
            if missing:
                raise FileNotFoundError(f"{prefix}: script bulunamadı: {missing}")
        else:
            scripts = sorted(s for s in Path("src").glob(f"{prefix}_*.py")
                             if not s.stem.endswith(HELPER_SUFFIXES))
        if not scripts:
            print(f"{prefix}: çalıştırılacak script yok (src/{prefix}_*.py henüz eklenmemiş).")
            return
        for s in scripts:
            run_py(s, *args)  # 1. hücrede tanımlı; script hata verirse durur
''')

for prefix, title in QUESTIONS:
    if prefix in ENABLED:
        listed = ", ".join(f"`{s}`" for s in QN_SCRIPTS[prefix]) or f"`src/{prefix}_*.py`"
        md(f"""
            ## {title}

            Çalışan script(ler): {listed}.{QN_NOTES.get(prefix, "")}
        """)
        splits = QN_STAGE_SPLITS.get(prefix)
        if splits:
            for k, args in enumerate(splits, start=1):
                arg_str = ", ".join(f'"{a}"' for a in args)
                code(f"""
                    # {title}: bölüm {k}/{len(splits)}
                    run_scripts("{prefix}", {arg_str})
                """)
        else:
            code(f"""
                run_scripts("{prefix}")
            """)
    else:
        md(f"""
            ## {title}

            Script'ler (`src/{prefix}_*.py`) eklendiğinde `QN_SCRIPTS["{prefix}"]` listesini doldurup
            (ya da boş bırakıp) aşağıdaki satırın yorumunu kaldırın.
        """)
        code(f"""
            # run_scripts("{prefix}")            # QN_SCRIPTS["{prefix}"] ya da src/{prefix}_*.py
            # run_py("src/{prefix}_<script>.py")  # ya da tek bir script
        """)

md("""
    ## Q5(e) — dondurulmuş final test değerlendirmesinin yeniden üretimi (en son)

    `src/q5_test.py --reproduce`: aynı dondurulmuş değerlendirmenin hesaplama düzeyinde yeniden üretimi; hiçbir
    karar alınmaz. Yalnızca resmi test koşusu yerelde yapılıp commit'lendikten sonra çalışır
    (`results/q5_test_DONE.json` ve `results/runtime_q5_test.json`'daki dondurma sha256'sı repodaki
    `results/q5_frozen.json` ile aynı olmalı); aksi halde reddeder (test Colab'da ilk kez değerlendirilemez).
    Çıktılar `results/q5_test_repro/<utc>/` altına yazılır (resmi dosyaların üzerine yazmaz) ve sonunda resmi
    `q5_test_*` tablolarıyla karşılaştırma özeti basılır.
""")

code(r'''
    run_py("src/q5_test.py", "--reproduce")
''')

md("""
    ## 6. Manifest üret ve sonuçları indir

    `results/manifest_colab.json`: her tablo için satır/sütun sayısı ve içerik hash'i (sayılar 10 anlamlı
    basamakla), figürlerin piksel boyutları ve ham verinin hash'i. Ardından `results/` klasörü zip'lenip
    indirilir. Bu zip'i yerelde proje kökünde `colab_results/` klasörüne açıp karşılaştırma komutunu
    çalıştırın (bkz. `colab/README.md`). Yerel Jupyter'da çalışırsa zip `colab_results/` altına yazılır
    ve indirme adımı atlanır.
""")

code("""
    run_py("src/results_manifest.py")
""")

code(r'''
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    label = "colab" if IN_COLAB else "local"
    # Colab: /content altına (proje dışı). Yerel: git'e girmeyen colab_results/ altına.
    zip_dir = BASE if IN_COLAB else Path("colab_results")
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / f"CENG463_results_{label}_{stamp}.zip"
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(Path("results").rglob("*")):
            if p.is_file():
                zf.write(p, p.as_posix())  # zip içinde: results/...
                n += 1
    print(f"{zip_path} ({n} dosya, {zip_path.stat().st_size / 1024:.1f} KB)")

    if IN_COLAB:
        from google.colab import files
        files.download(str(zip_path))
''')

md("""
    ## 7. Yerelde karşılaştırma

    İndirilen zip'i yerelde proje köküne `colab_results/` klasörü olarak açın
    (içinde `colab_results/results/...` olacak şekilde), sonra proje kökünden:

    ```
    python src/env_report.py
    python src/results_manifest.py
    python src/results_manifest.py --compare results/manifest_local.json colab_results/results/manifest_colab.json
    ```

    Çıktı: aynı hash'li tablolar, tolerans içinde (`math.isclose`, rel/abs 1e-9) kalanlar, yalnız satır sırası
    farklı olanlar, gerçekten farklı olanlar (ilk farklı hücrelerle), eksik tablo/figür/ham veri.
    Çıkış kodu 0 = aynı ya da tolerans içinde, 1 = fark var.
""")


# --------------------------------------------------------------------- yaz + doğrula
def _fill_placeholders() -> None:
    values = {
        "__GITHUB_USER__": GITHUB_USER,
        "__REPO_NAME__": REPO_NAME,
        "__REPO_BRANCH__": REPO_BRANCH,
        "__QN_SCRIPTS__": repr(QN_SCRIPTS),
    }
    for c in cells:
        src = "".join(c["source"])
        for k, v in values.items():
            src = src.replace(k, v)
        assert "__" + "GITHUB_USER__" not in src
        c["source"] = _lines(src)


def build() -> dict:
    _fill_placeholders()
    for i, c in enumerate(cells, 1):
        c["id"] = f"cell-{i:02d}"
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": OUT.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and isinstance(nb["nbformat_minor"], int)
    assert isinstance(nb["metadata"], dict) and isinstance(nb["cells"], list) and nb["cells"]
    ids = set()
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code"), c["cell_type"]
        assert isinstance(c["source"], list) and all(isinstance(s, str) for s in c["source"])
        assert isinstance(c["metadata"], dict)
        assert c["id"] not in ids
        ids.add(c["id"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and "execution_count" in c
    try:
        import nbformat
    except ImportError:
        print("nbformat paketi yok; yapısal kontrol geçti (şema doğrulaması atlandı).")
    else:
        nbformat.validate(nbformat.read(str(path), as_version=4))
        print("nbformat şema doğrulaması geçti.")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"OK: {path.name} — {len(nb['cells'])} hücre ({n_code} code)")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    validate(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
