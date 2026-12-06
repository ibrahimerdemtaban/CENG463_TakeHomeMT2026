# Colab'da çalıştırma ve yerel ile karşılaştırma

Notebook: `colab/CENG463_colab.ipynb`. Elle düzenlemeyin; `python colab/build_notebook.py` ile
üretilir (GitHub kullanıcı adı, branch ve soru script'leri o dosyanın başındaki sabitlerdedir).

Repo: https://github.com/ibrahimerdemtaban/CENG463_TakeHomeMT2026 (branch `main`)

## 1. Notebook'u Colab'da açma

**Repo akışı (asıl yol):** notebook'u doğrudan GitHub'dan açın:

https://colab.research.google.com/github/ibrahimerdemtaban/CENG463_TakeHomeMT2026/blob/main/colab/CENG463_colab.ipynb

1. hücre repoyu `/content/ceng463/CENG463_TakeHomeMT2026` altına klonlar. Hücre tekrar
çalıştırılırsa klon `git fetch --depth 1 origin main` + `git reset --hard FETCH_HEAD` +
`git clean -fd results/` ile repodaki son hale getirilir (Colab kopyasındaki değişiklikler atılır).

**Zip akışı (yedek yol, repoya erişim yoksa):** notebook'taki `GITHUB_USER = ""` yapın,
*File → Upload notebook* ile açın. Zip'i yerelde proje kökünde **PowerShell'de** Windows'un
kendi tar'ı ile oluşturun (`C:\Windows\System32\tar.exe`; Git Bash'teki GNU tar `-a` ile zip
üretmez). `.venv` ve `results` dahil edilmez; `data/raw` eklenirse Colab yerelle aynı ham veriyi kullanır:

```
C:\Windows\System32\tar.exe -a -c -f CENG463_project.zip --exclude=__pycache__ requirements.txt src colab data
```

## 2. Colab'da adımlar

1. **1. Kurulum** hücresi: repo klonlanır (zip akışında dosya seçme penceresi açılır).
2. **2. Python sürümü ve paketler**: `requirements.txt` kurulur. "UYARI ... Restart session" çıkarsa
   *Runtime → Restart session*, sonra 1. hücreyi tekrar çalıştırın.
3. **3. Eski sonuçları temizle** → **4. Ortam raporu** → **5. Faz 1**.
4. Soru hücreleri: Q1 (`src/q1_bank.py`) hazır çalışır; Q2–Q5 hücreleri script'ler eklenince
   yorumdan çıkarılır (`colab/build_notebook.py` içindeki `QN_SCRIPTS` / `ENABLED`).
5. **6. Manifest üret ve sonuçları indir**: `CENG463_results_colab_<tarih>.zip` indirilir
   (`results/manifest_colab.json`, `results/env_colab.json`, tablolar ve figürler).

Ham veri: repo akışında `data/raw/` `.gitignore`'da olduğu için klonda yoktur ve script'ler veriyi
kaynaktan yeniden indirir. Yerelle aynı veri kullanılıp kullanılmadığı manifest'teki ham veri
hash'iyle kontrol edilir.

## 3. Yerel ortam

`requirements.txt` yalnızca deney paketlerini içerir (Colab da bunu kurar). `requirements-local.txt`
bunu içerir ve yerel Jupyter için `ipykernel` ekler; Colab'da kurmayın.

```
uv venv --python 3.13.6 .venv
.venv\Scripts\python -m pip install -r requirements-local.txt
```

## 4. Yerelde karşılaştırma

İndirilen zip'i proje kökünde `colab_results/` klasörüne açın (sonuç: `colab_results/results/...`;
`colab_results/` zaten `.gitignore`'da). Notebook yerel Jupyter'da çalıştırılırsa zip'i de doğrudan
`colab_results/` altına yazar. Proje kökünden:

```
.venv\Scripts\python src/env_report.py
.venv\Scripts\python src/results_manifest.py
.venv\Scripts\python src/results_manifest.py --compare results/manifest_local.json colab_results/results/manifest_colab.json
```

Karşılaştırma nasıl çalışır:

- **Hash:** sayılar 10 **göreli** anlamlı basamakla (`.10g`) yazılıp hash'lenir. `3703` ile `3703.0`
  aynı sayılır; küçük değerler sıfıra yuvarlanmaz (1e-8 ile 2e-8 farklı hash verir). Sınır: hash'i
  aynı olan tablolarda ~1e-10 göreli altındaki farklar görünmez; bu, aşağıdaki toleransın içindedir.
- **Hash'i farklı tablolar** CSV'lerden tam değerlerle yeniden okunur ve hücreler
  `math.isclose(rel_tol=1e-9, abs_tol=1e-9)` ile sınıflandırılır (`--rel-tol`, `--abs-tol`):
  - *tolerans içinde*: fark sayılmaz.
  - *sıra farklı*: satırlar sıralanınca aynı; fark sayılmaz (`--strict-order` ile sayılır).
  - *FARKLI*: ilk farklı hücreler gösterilir (`--max-diffs N`).
- **LaTeX tabloları** (`results/tables/*.tex`) düz metin olarak hash'lenir (CRLF/LF ve satır sonu
  boşlukları normalize edilir); farklıysa ilk farklı satır gösterilir ve fark sayılır.
- `results/runtime_*.json` (çalışma süreleri) manifest'e girmez; makineler arasında doğal olarak farklıdır.
- **Fark sayılanlar:** yalnız bir tarafta olan tablo, figür ya da ham veri dosyası; ham veri hash
  farkı; 0 byte ya da okunamayan figür; piksel boyutu farklı figür. Figürlerin piksel içeriği
  karşılaştırılmaz (PNG çıktısı platforma göre değişebilir).
- **Çıkış kodu:** `0` aynı ya da tolerans içinde, `1` fark var, `2` hata.
- Ortam farkları için `results/env_local.json` ile `colab_results/results/env_colab.json`
  dosyalarını karşılaştırın (paket sürümleri, BLAS, CPU).
