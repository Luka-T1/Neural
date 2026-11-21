# Naivni organizam: rođenje bez znanja

Status: confidence `speculative`; validirano = NE (vidi „Rezultati“ i ograničenja).

## Ideja

Početak svake epizode je **rođenje**. Organizam ne dobija nikakvo preneto znanje („roditelja“ nema),
ne zna svoj cilj (ne zna da treba da pobegne, ni da postoji „više dimenzija“) i ne zna šta njegovi
kanali i izlazi znače. Sve što radi mora da izađe iz interakcije sopstvenog tela sa svetom.
Ponašanje je stohastično: šum, trzaji i lomljenje simetrije zavise od seeda.

Stari `Organism` (half-center CPG sa A/B kvadraturom) ostaje samo kao kontrola `innate_cpg`, jer je u
njemu rešenje bilo ugrađeno: `frozen` i `no_da` su bežali isto kao `full` u svih pet run-ova Dela 2
(`docs/experiment_design.md` (l)).

## Telo ili znanje

Kriterijum (izveštaj istraživanja, `research/reports/Učenje kroz telo bez urođenog znanja.md`):
komponenta je **telo** ako ne zavisi od zadatka i njeni parametri nisu birani da bi organizam dobro
radio zadatak; **znanje** je sve što je nameštano da bi organizam uspeo.

| deo | status u `NaiveOrganism` |
|---|---|
| 9 receptora × 5 senzornih neurona (on/off) | telo; kanali su anonimni (k0–k8) |
| 4 motorne pule × 8 motoneurona | telo; pule nemaju međusobne veze ni značenje |
| LIF ćelije, refrakcija, adaptacija sa nasumičnim τ_w ∈ [100, 800] ms | telo (ćelijska raznolikost) |
| retka nasumična povezanost E/I (p = 0.1–0.2) | telo (generički supstrat) |
| spontani šum, intrinzička homeostaza praga | telo |
| DA-STDP (sens→E, E→E, E→motor), DA = novost sopstvenih senzacija | fiksna pravila učenja (telo); sadržaj se uči |
| half-center CPG, parovi A/B, recipročna inhibicija, detune, A↔B maska | **uklonjeno** (bilo je znanje) |
| unapred zadata mapa senzor→motor | **uklonjeno**; mape M i C kreću od nule |

## Ljudske komponente, jedna po jedna

Komponente su u `neural.organism.naive.COMPONENTS` i biraju se sa `--components`. Redosled prati
biološki razvoj (spontana aktivnost → reaferencija → zatvorena petlja → predikcija → motivacija → ciljevi).

| # | komponenta | status | šta daje | izvor |
|---|---|---|---|---|
| 0 | supstrat: šum, homeostaza praga | ✓ uvek uključeno | živa, stabilna mreža | Turrigiano 2008; Zenke 2017 |
| 1 | `twitches`: retki trzaji jedne pule (REM trzaji) | ✓ | čista povratna informacija „pomerio sam X → promenio se kanal Y“ | Blumberg 2013; Petersson 2003 |
| 2 | `dep`: samoorganizacija kroz telo (DEP) + inverzni model M iz eferentne kopije | ✓ | koordinacija i ritam iz petlje telo–svet, bez CPG-a | Der & Martius 2015 (PNAS) |
| 3 | inhibitorni STDP (Vogels) | planirano | E/I ravnoteža dok mreža uči | Vogels 2011 |
| 4 | model unapred (predikcija sopstvenih senzacija), oduzimanje reaferencije | planirano | razlikovanje „ja“ od „svet“ | Tiriac & Blumberg 2016; Urbanczik & Senn 2014 |
| 5 | radoznalost po napretku učenja (LP) kao treći faktor umesto sirove novosti | planirano | gubi interes za savladano i za nepredvidivo („noisy TV“) | Oudeyer 2007; Burda 2019 |
| 6 | urođena valenca (hemijska „glad“) | planirano, mora se prijaviti | nagon da nastavi kretanje | — |
| 7 | brbljanje ciljevima + test dimenzije d = e + m − b | planirano | operacionalno „shvatio je da postoji više“ | Rolf 2010; Laflaquière 2012/2018 |

Svaka nova komponenta se uvodi tek posle ablacije prethodnih: isti seedovi sa i bez nje.

## Pokretanje

```bash
python -m experiments.dimension_escape --dims 2 --seeds 10 --duration-ms 60000 --out <dir>          # naive, sve komponente
python -m experiments.dimension_escape --dims 2 --seeds 10 --components twitches --out <dir>        # ablacija
python -m experiments.dimension_escape --dims 2 --seeds 10 --components --out <dir>                 # bez komponenti
python -m experiments.dimension_escape --dims 2 --seeds 10 --organism innate_cpg --out <dir>        # stara kontrola
neural run innate                                                                                    # isto, preko CLI
```

Uslovi su isti kao ranije: `full`, `random_motor`, `frozen` (nema učenja: DA-STDP, DEP mape i
homeostaza praga stoje), `no_da` (bez faznog DA).

## Interfejs eksperimenta

```bash
python -m experiments.dimension_escape.viewer --dims 3 --seeds 0 1 2 --duration-ms 20000 --out experiments/dimension_escape/viewer/out
```
Otvoriti `experiments/dimension_escape/viewer/out/index.html` (radi i kao `file://`). Panel „misli“ se gradi
**samo** iz signala organizma: 9 anonimnih kanala, sopstveni izlaz, trzaji, DA/novost i naučene mape M i C.
Pogled posmatrača (položaj, faze 0D→1D→nD, bekstvo) obojen je plavo i nikad ne ulazi u misli.

## Rezultati

Run (2026-11-21, ovaj kod): `python -m experiments.dimension_escape --dims 2 --seeds 10 --duration-ms 60000`,
organizam `naive` sa obe komponente (`twitches`, `dep`). t_esc je medijana među onima koji su pobegli.

| uslov | pobegli/10 | medijana t_esc (ms) | IQR (ms) | Holm p vs full (Fisher) | MWU p (t_esc) |
|---|---|---|---|---|---|
| full | 10 | 4870 | 3039–13628 | – | – |
| random_motor | 2 | 14300 | 12327–16205 | 0.0021 | 0.0005 |
| frozen (bez učenja) | 10 | 16000 | 8037–24757 | 1.0 | 0.063 |
| no_da | 9 | 3320 | 2924–5072 | 1.0 | 0.65 |

Sekundarno (srednje po seedu): PLV q_A/q_B full 0.46, no_da 0.49, frozen 0.18, random 0.11; srednja |Ȧ| full 0.56,
frozen 0.15. DA leakage audit: ρ(DA, |ẋ⊥|) = 0.17 i ρ(DA, |ẋ0|) = 0.17 u full (nema izdvojenog curenja dimenzije).

Ablacija komponenti (isti seedovi 0..9, uslov full, 2D, 60 s, `--components ...`):

| komponente | pobegli/10 | medijana t_esc (ms) | PLV | srednja \|Ȧ\| |
|---|---|---|---|---|
| nijedna (samo supstrat) | 0 | – | 0.30 | 0.03 |
| `twitches` | 9 | 17000 | 0.21 | 0.21 |
| `dep` | 1 | 15700 | 0.59 | 0.36 |
| `twitches` + `dep` | 10 | 4870 | 0.46 | 0.56 |

Bez komponenti „novorođenče“ se jedva pomera. Trzaji daju pokret (i bekstvo kroz slučaj, sporo), DEP daje
koordinaciju (najveći PLV) ali bez trzaja retko izlazi iz mirovanja; tek zajedno daju brzo bekstvo.

Tumačenje (iskreno):
- Bez urođenog CPG-a organizam i dalje beži u 2D, mnogo bolje od nasumičnog motora (10/10 naspram 2/10).
- Učenje kroz telo (DEP) ubrzava bekstvo oko 3× u odnosu na `frozen` (4.9 s naspram 16 s) i daje fazno
  zaključavanje (PLV 0.46 naspram 0.18), ali razlika u t_esc nije značajna na 10 seedova (MWU p = 0.063).
- `frozen` (samo telo, trzaji i šum, bez ikakvog učenja) ipak pobegne 10/10 za 60 s: žleb u 2D je slab, pa
  ga i neučeno telo vremenom napusti. Za jak test učenja treba teži svet (jednostrani zid, `--escape-sign`,
  ili kraće trajanje) i više seedova (≥ 20).
- DA novost nije potrebna (no_da ≈ full): sadašnje učenje nosi DEP, ne DA-STDP. To je sledeći razlog za
  komponentu 5 (napredak učenja umesto sirove novosti).
- Kontrola `innate_cpg` je iz Dela 2: 10/10, medijana 865 ms (brži, jer je rešenje bilo ugrađeno).
