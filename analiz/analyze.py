# -*- coding: utf-8 -*-
"""Kaggle ciktilarindan (runs/ klasoru) makale tablolari ve grafiklerini uretir.
Kullanim: python analyze.py --runs <runs_klasoru> --out <cikti_klasoru>
Uretir: tablolar (CSV + LaTeX), en az 7 sekil (PDF+PNG), ozet.txt
"""
import os, glob, json, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
          'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
          'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']
NC = 15
METH = {'D0': 'D0 Nearest', 'D1': 'D1 Bicubic', 'D2': 'D2 HPF', 'D5a': 'D5a HPF 20 m only', 'D5b': 'D5b HPF 60 m only'}
COL = {'D0': '#257de0', 'D1': '#f47230', 'D2': '#00b894', 'D5a': '#6a4ce2', 'D5b': '#8a8a8a', 'D6_bicubic': '#f2a600', 'D6_hpf': '#ee7fac'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
PAPER = dict(mIoU=64.3, macroF1=76.0, OA=89.1)
# Kucuk hedef grubu (oneride: egitim kumesinde ort. baglantili bilesen alani <=100 px).
# Kesin uyelik egitim kumesinden hesaplanmalidir; varsayilan grup asagidadir.
SMALL = [0, 4, 8, 11, 12, 13]   # Marine Debris, Ship, Foam, Waves&Wakes, Oil Platform, Jellyfish


FIG_LANG = os.environ.get('FIG_LANG', 'en')
TR = {'Epoch': 'Epok', 'Loss': 'Kayıp', 'train': 'eğitim', 'validation (EMA)': 'doğrulama (EMA)',
      'Validation mIoU (%)': 'Doğrulama mIoU (%)', 'mIoU (%)': 'mIoU (%)', 'Macro-F1 (%)': 'Makro-F1 (%)',
      ' paper': ' makale', 'IoU (%)  (* small-target class)': 'IoU (%)  (* küçük hedef sınıfı)',
      'IoU difference vs. D0 (points)': "D0'a göre IoU farkı (puan)", 'Predicted': 'Tahmin', 'True': 'Gerçek',
      '% of true class': 'gerçek sınıfın %', 'D6 test-only\n': 'D6 yalnız test\n', 'Test mIoU (%)': 'Test mIoU (%)',
      'Inference time per patch, 8x TTA (ms)': 'Yama başına çıkarım süresi, 8x TTA (ms)',
      'mIoU difference, scene-level bootstrap 95% CI (points)': 'mIoU farkı, sahne düzeyinde bootstrap %95 GA (puan)',
      'RMSE (reflectance)': 'RMSE (yansıma)', 'SAM (degrees)': 'SAM (derece)'}
def MN(m):
    return {'bicubic': 'bikübik' if FIG_LANG == 'tr' else 'bicubic', 'hpf': 'HPF'}.get(m, m)
def T(x):
    return TR.get(x, x) if FIG_LANG == 'tr' else x
if FIG_LANG == 'tr':
    LABELS = ['Deniz çöpü', 'Yoğun Sargassum', 'Seyrek yüzen alg', 'Doğal organik madde', 'Gemi', 'Petrol sızıntısı',
              'Deniz suyu', 'Sediment yüklü su', 'Köpük', 'Bulanık su', 'Sığ su', 'Dalga ve iz', 'Petrol platformu',
              'Denizanası', 'Müsilaj']
    METH = {'D0': 'D0 En yakın komşu', 'D1': 'D1 Bikübik', 'D2': 'D2 HPF', 'D5a': 'D5a HPF yalnız 20 m', 'D5b': 'D5b HPF yalnız 60 m'}

plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def scores(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    present = (tp + fp + fn) > 0
    iou = np.where(present, tp / np.maximum(tp + fp + fn, 1), np.nan)
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return dict(mIoU=100 * np.nanmean(iou), macroF1=100 * f1[present].mean(), OA=100 * tp.sum() / cm.sum(),
                iou=100 * iou, prec=100 * p, rec=100 * r, f1=100 * f1)


def load(runs):
    R = {}
    for f in sorted(glob.glob(os.path.join(runs, 'results', '*.npz'))):
        tag = os.path.basename(f)[:-4]
        d = np.load(f, allow_pickle=True)
        R[tag] = dict(names=d['names'], cms=d['cms'], times=d['times'], mem=float(d['gpu_mem']))
    return R


def group(R, prefix):
    return [R[k] for k in sorted(R) if k.startswith(prefix)]


def scene_of(name):
    return str(name).rsplit('_', 1)[0]


def paired_bootstrap(runsA, runsB, n=10000, seed=0):
    """Sahne bazli eslestirilmis bootstrap: fark = A - B (mIoU ve macro-F1, puan)."""
    names = runsA[0]['names']
    for r in runsA + runsB:
        assert list(r['names']) == list(names), 'yama sirasi farkli'
    scenes = np.array([scene_of(x) for x in names]); us = np.unique(scenes)
    idx = [np.where(scenes == s)[0] for s in us]
    A = sum(r['cms'] for r in runsA) / len(runsA)  # tohum ortalamasi (yama x 15 x 15)
    B = sum(r['cms'] for r in runsB) / len(runsB)
    SA = np.stack([A[i].sum(0) for i in idx]); SB = np.stack([B[i].sum(0) for i in idx])
    rng = np.random.default_rng(seed); dI, dF = [], []
    for _ in range(n):
        b = rng.integers(0, len(us), len(us))
        a, c = scores(SA[b].sum(0)), scores(SB[b].sum(0))
        dI.append(a['mIoU'] - c['mIoU']); dF.append(a['macroF1'] - c['macroF1'])
    dI, dF = np.array(dI), np.array(dF)
    pt_a, pt_b = scores(SA.sum(0)), scores(SB.sum(0))
    p = 2 * min((dI <= 0).mean(), (dI >= 0).mean())
    return dict(dIoU=pt_a['mIoU'] - pt_b['mIoU'], ci=np.percentile(dI, [2.5, 97.5]),
                dF1=pt_a['macroF1'] - pt_b['macroF1'], ciF=np.percentile(dF, [2.5, 97.5]), p=max(p, 1 / n))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, name + '.' + ext))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    R = load(a.runs)
    G = {k: group(R, k + '_') for k in METH}
    G = {k: v for k, v in G.items() if v}
    D6 = {m: group(R, 'D6_%s_on_D0' % m) for m in ('bicubic', 'hpf')}
    D6 = {m: v for m, v in D6.items() if v}
    txt = []

    # ---------- Tablo: yontem ozetleri (ortalama +- std, tohumlar) ----------
    summ = {}
    for k, runs in list(G.items()) + [('D6_' + m, v) for m, v in D6.items()]:
        S = [scores(r['cms'].sum(0)) for r in runs]
        summ[k] = {q: (np.mean([s[q] for s in S]), np.std([s[q] for s in S])) for q in ('mIoU', 'macroF1', 'OA')}
        summ[k]['iou'] = np.nanmean([s['iou'] for s in S], 0)
        summ[k]['iou_sd'] = np.nanstd([s['iou'] for s in S], 0)
        summ[k]['small'] = np.mean([np.nanmean(s['iou'][SMALL]) for s in S])
        summ[k]['ms'] = 1000 * np.mean([r['times'].mean() for r in runs])
        summ[k]['n'] = len(runs)
    with open(os.path.join(a.out, 'tablo_yontemler.csv'), 'w') as f:
        f.write('yontem,n_tohum,mIoU,mIoU_sd,macroF1,macroF1_sd,OA,OA_sd,kucuk_hedef_IoU,ms_yama\n')
        for k, s in summ.items():
            f.write('%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f\n' % (k, s['n'], *s['mIoU'], *s['macroF1'], *s['OA'], s['small'], s['ms']))
    # LaTeX karsilastirma tablosu (hocanin istedigi 3 sutun)
    best = max([k for k in G if k in ('D1', 'D2')], key=lambda k: summ[k]['mIoU'][0], default=None)
    pm = lambda v: '%.1f $\\pm$ %.1f' % v
    tex = ['\\begin{tabular}{lccc}', '\\toprule',
           'Metric & Paper \\cite{kikaki2024mados} & Reproduction (D0) & Improved (%s) \\\\' % (best or '-'), '\\midrule']
    for q, lab in (('mIoU', 'mIoU (\\%)'), ('macroF1', 'Macro-F1 (\\%)'), ('OA', 'Overall acc. (\\%)')):
        tex.append('%s & %.1f & %s & %s \\\\' % (lab, PAPER[q], pm(summ['D0'][q]) if 'D0' in summ else '-', pm(summ[best][q]) if best else '-'))
    tex.append('Small-target IoU (\\%%) & -- & %.1f & %s \\\\' % (summ['D0']['small'] if 'D0' in summ else float('nan'), '%.1f' % summ[best]['small'] if best else '-'))
    tex += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(a.out, 'tablo_karsilastirma.tex'), 'w').write('\n'.join(tex))

    # ---------- Bootstrap + Holm (karar kurali) ----------
    tests = []
    if 'D0' in G:
        for k in [k for k in G if k != 'D0']:
            tests.append((k, 'D0', paired_bootstrap(G[k], G['D0'])))
        for m, v in D6.items():
            tests.append(('D6_' + m, 'D0', paired_bootstrap(v, G['D0'])))
    if tests:
        adj = holm(np.array([t[2]['p'] for t in tests]))
        with open(os.path.join(a.out, 'tablo_bootstrap.csv'), 'w') as f:
            f.write('karsilastirma,dmIoU,CI_alt,CI_ust,dF1,CIF_alt,CIF_ust,p,p_holm,tohum_sd_D0,karar\n')
            for (k, ref, t), ph in zip(tests, adj):
                sd = summ[ref]['mIoU'][1]
                ok = (abs(t['dIoU']) > sd) and (t['ci'][0] > 0 or t['ci'][1] < 0) and ph < 0.05
                f.write('%s vs %s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.2f,%s\n' % (k, ref, t['dIoU'], *t['ci'], t['dF1'], *t['ciF'], t['p'], ph, sd, 'anlamli_fark' if ok else 'anlamli_degil'))
                txt.append('%s vs D0: dmIoU %+.2f [%.2f, %.2f], p_holm=%.4f -> %s' % (k, t['dIoU'], *t['ci'], ph, 'ANLAMLI FARK' if ok else 'anlamli degil'))

    # ---------- Sinif bazli tablo ----------
    with open(os.path.join(a.out, 'tablo_sinif_iou.csv'), 'w') as f:
        f.write('sinif,' + ','.join(summ) + '\n')
        for c in range(NC):
            f.write(LABELS[c] + ',' + ','.join('%.1f' % summ[k]['iou'][c] for k in summ) + '\n')

    keys = list(G)
    # Sekil 1: kayip egrileri (D0, ilk tohum + digerleri)
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 2.6), sharey=True, squeeze=False)
    for ax, k in zip(axs[0], keys):
        for h in sorted(glob.glob(os.path.join(a.runs, k + '_*', 'history.csv'))):
            H = np.loadtxt(h, delimiter=',', ndmin=2)
            ax.plot(H[:, 0], H[:, 1], color=COL[k], lw=1.5, alpha=0.9)
            ax.plot(H[:, 0], H[:, 2], color=COL[k], lw=1.5, ls='--', alpha=0.9)
        ax.set_title(METH[k], color=INK); ax.set_xlabel(T('Epoch'))
    axs[0][0].set_ylabel(T('Loss')); axs[0][0].plot([], [], 'k-', label=T('train')); axs[0][0].plot([], [], 'k--', label=T('validation (EMA)')); axs[0][0].legend()
    save(fig, a.out, 'fig_loss_curves')

    # Sekil 2: dogrulama mIoU - epok
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for k in keys:
        Hs = [np.loadtxt(h, delimiter=',', ndmin=2) for h in sorted(glob.glob(os.path.join(a.runs, k + '_*', 'history.csv')))]
        if not Hs: continue
        L = min(len(H) for H in Hs); M = np.stack([H[:L, 3] for H in Hs]) * 100
        ax.plot(Hs[0][:L, 0], M.mean(0), color=COL[k], lw=2, label=METH[k])
        ax.fill_between(Hs[0][:L, 0], M.min(0), M.max(0), color=COL[k], alpha=0.15, lw=0)
    ax.set_xlabel(T('Epoch')); ax.set_ylabel(T('Validation mIoU (%)')); ax.legend()
    save(fig, a.out, 'fig_val_miou_epochs')

    # Sekil 3: yontem karsilastirma (mIoU, macro-F1) + tohum noktalari
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, q, lab in zip(axs, ('mIoU', 'macroF1'), ('mIoU (%)', T('Macro-F1 (%)'))):
        for i, k in enumerate(keys):
            vals = [scores(r['cms'].sum(0))[q] for r in G[k]]
            ax.bar(i, np.mean(vals), 0.6, color=COL[k], yerr=np.std(vals), capsize=3, ecolor=INK2)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, s=14, color=INK, zorder=3)
        ax.axhline(PAPER[q], color=INK2, ls=':', lw=1); ax.text(len(keys) - 0.5, PAPER[q], T(' paper'), va='center', color=INK2, fontsize=7)
        allv = [scores(r['cms'].sum(0))[q] for k in keys for r in G[k]]
        lo_ = min(allv + [PAPER[q]]) - 4; ax.set_ylim(lo_, max(allv + [PAPER[q]]) + 3)
        for i, k in enumerate(keys):
            m_ = np.mean([scores(r['cms'].sum(0))[q] for r in G[k]])
            ax.text(i, lo_ + 0.6, '%.1f' % m_, ha='center', va='bottom', color='white', fontsize=8, weight='bold')
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([METH[k].replace(' ', '\n', 1) for k in keys], fontsize=8); ax.set_ylabel(lab); ax.grid(axis='x', visible=False)
    save(fig, a.out, 'fig_method_comparison')

    # Sekil 4: sinif bazli IoU (gruplu yatay cubuk)
    order = np.argsort(-np.nan_to_num(summ['D0']['iou'] if 'D0' in summ else summ[keys[0]]['iou']))
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); h = 0.8 / len(keys)
    for j, k in enumerate(keys):
        ax.barh(np.arange(NC) + (j - (len(keys) - 1) / 2) * h, np.nan_to_num(summ[k]['iou'][order]), h * 0.9, color=COL[k], label=METH[k])
    ax.set_yticks(range(NC)); ax.set_yticklabels([LABELS[i] + (' *' if i in SMALL else '') for i in order]); ax.invert_yaxis()
    ax.set_xlabel(T('IoU (%)  (* small-target class)')); ax.legend(loc='lower right'); ax.grid(axis='y', visible=False)
    save(fig, a.out, 'fig_per_class_iou')

    # Sekil 5: D0'a gore sinif bazli IoU farki
    if 'D0' in summ and len(keys) > 1:
        fig, ax = plt.subplots(figsize=(6.2, 4.6)); others = [k for k in keys if k != 'D0']; h = 0.8 / len(others)
        for j, k in enumerate(others):
            ax.barh(np.arange(NC) + (j - (len(others) - 1) / 2) * h, np.nan_to_num(summ[k]['iou'][order] - summ['D0']['iou'][order]), h * 0.9, color=COL[k], label=METH[k] + ' - D0')
        ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(NC)); ax.set_yticklabels([LABELS[i] for i in order]); ax.invert_yaxis()
        ax.set_xlabel(T('IoU difference vs. D0 (points)')); ax.legend(); ax.grid(axis='y', visible=False)
        save(fig, a.out, 'fig_per_class_delta')

    # Sekil 6: en iyi yontemin karisiklik matrisi (satir normalize)
    kb = best or keys[0]
    cm = sum(r['cms'].sum(0) for r in G[kb]).astype(float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(6.4, 5.6)); im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=100)
    for i in range(NC):
        for j in range(NC):
            if cmn[i, j] >= 5: ax.text(j, i, '%.0f' % cmn[i, j], ha='center', va='center', fontsize=6, color='white' if cmn[i, j] > 55 else INK)
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC)); ax.set_xticklabels(LABELS, rotation=90, fontsize=7); ax.set_yticklabels(LABELS, fontsize=7)
    ax.set_xlabel(T('Predicted')); ax.set_ylabel(T('True')); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.046, label=T('% of true class'))
    save(fig, a.out, 'fig_confusion_best')

    # Sekil 7: ablation (D0, D1, D2 egitimli; D6 sadece testte)
    abl = [(METH[k].replace(' ', '\n', 1), k, summ[k]['mIoU']) for k in keys] + [(T('D6 test-only\n') + MN(m), 'D6_' + m, summ['D6_' + m]['mIoU']) for m in D6]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for i, (lab, k, (m_, s_)) in enumerate(abl):
        ax.bar(i, m_, 0.6, yerr=s_, capsize=3, color=COL[k], ecolor=INK2); ax.text(i, m_ + s_ + 0.3, '%.1f' % m_, ha='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(abl))); ax.set_xticklabels([x[0] for x in abl], fontsize=7); ax.set_ylabel(T('Test mIoU (%)')); ax.grid(axis='x', visible=False)
    vals = [x[2][0] for x in abl]; tops = [x[2][0] + x[2][1] for x in abl]; ax.set_ylim(min(vals) - 5, max(tops) + 1.5)
    save(fig, a.out, 'fig_ablation')

    # Sekil 8: hiz - basari dengesi
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    wald = {}
    wf = os.path.join(a.runs, 'results', 'wald_test.csv')
    if os.path.exists(wf):
        for line in open(wf).read().split('\n')[1:]:
            if line: m, r, s, t = line.split(','); wald[m] = (float(r), float(s), float(t))
    mkey = {'D0': 'nearest', 'D1': 'bicubic', 'D2': 'hpf'}
    for k in keys:
        ax.errorbar(summ[k]['ms'], summ[k]['mIoU'][0], yerr=summ[k]['mIoU'][1], fmt='o', ms=8, color=COL[k], ecolor=COL[k], capsize=3, label=METH[k])
    ax.set_xlabel(T('Inference time per patch, 8x TTA (ms)')); ax.set_ylabel(T('Test mIoU (%)')); ax.legend()
    save(fig, a.out, 'fig_speed_accuracy')

    # Sekil 9: bootstrap guven araliklari (orman grafigi)
    if tests:
        fig, ax = plt.subplots(figsize=(4.8, 0.6 + 0.5 * len(tests)))
        for i, (k, ref, t) in enumerate(tests):
            ax.errorbar(t['dIoU'], i, xerr=[[t['dIoU'] - t['ci'][0]], [t['ci'][1] - t['dIoU']]], fmt='o', ms=7, color=COL.get(k, INK), capsize=3)
        ax.axvline(0, color=INK2, lw=1, ls=':'); ax.set_yticks(range(len(tests))); ax.set_yticklabels([METH.get(t[0], 'D6 ' + MN(t[0][3:])) + ' - D0' for t in tests])
        ax.set_xlabel(T('mIoU difference, scene-level bootstrap 95% CI (points)')); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
        save(fig, a.out, 'fig_bootstrap_ci')

    # Sekil 10: Wald RMSE / SAM
    if wald:
        fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.4))
        for ax, j, lab in zip(axs, (0, 1), (T('RMSE (reflectance)'), T('SAM (degrees)'))):
            ms_ = [m for m in ('nearest', 'bicubic', 'hpf') if m in wald]
            ax.bar(range(len(ms_)), [wald[m][j] for m in ms_], 0.6, color=[COL[{v: k for k, v in mkey.items()}[m]] for m in ms_])
            ax.set_xticks(range(len(ms_))); ax.set_xticklabels(['D0', 'D1', 'D2'][:len(ms_)]); ax.set_ylabel(lab); ax.grid(axis='x', visible=False)
        save(fig, a.out, 'fig_wald_quality')
        txt.append('Wald: ' + json.dumps(wald))

    # Egitim suresi
    for k in keys:
        secs = [float(open(f).read()) for f in glob.glob(os.path.join(a.runs, k + '_*', 'train_seconds.txt'))]
        if secs: txt.append('%s egitim suresi: %.1f +- %.1f saat' % (k, np.mean(secs) / 3600, np.std(secs) / 3600))
    for k, s in summ.items():
        txt.insert(0, '%s (n=%d): mIoU %.2f+-%.2f | F1 %.2f+-%.2f | OA %.2f | kucuk hedef IoU %.1f | %.1f ms' % (k, s['n'], *s['mIoU'], *s['macroF1'], s['OA'][0], s['small'], s['ms']))
    open(os.path.join(a.out, 'ozet.txt'), 'w').write('\n'.join(txt) + '\n')
    print('\n'.join(txt))


if __name__ == '__main__':
    main()
