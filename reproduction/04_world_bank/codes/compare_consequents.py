"""Paired reproduction of manuscript v3 with triangular/trapezoidal outputs."""
import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.model_selection import KFold

import experiment_core as core
from defuzzification import export_comparison, point_predictions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SHAPES = ("triangle", "trapezoid")
QUANTIFIERS = (("simple", False), ("confidence", True))
EXPECTED = {
    "simple": np.array([[.16930,27.21,0],[.17109,27.64,0],[.24788,37.64,187],
                        [.13153,16.63,25],[.17000,27.52,0],[.20459,34.07,0]]),
    "confidence": np.array([[.10512,18.55,0],[.10490,18.64,0],[.25444,38.66,192],
                            [.09575,13.78,53],[.10984,19.53,0],[.20459,34.07,0]])}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checks():
    y = np.linspace(0,100,10001)
    triangle = core.output_memberships(y,"triangle")
    trapezoid = core.output_memberships(y,"trapezoid")
    np.testing.assert_allclose(triangle.sum(axis=1),1,atol=1e-14)
    np.testing.assert_allclose(trapezoid.max(axis=1),1,atol=1e-14)
    assert np.all((trapezoid>=0)&(trapezoid<=1))
    assert trapezoid.sum(axis=1).max()==2
    np.testing.assert_array_equal(core.output_memberships(np.array([12.5]),"trapezoid"),
                                  [[1,1,0,0,0]])
    np.testing.assert_allclose(core.product_implication(np.array([0,.5,1,.2]),
                                                        np.array([0,.25,0,.8])),[1,.5,0,1])
    for m,eta in {(s[0],s[1]) for s in core.SETTINGS}:
        np.testing.assert_allclose(core.input_memberships(y,m,eta).max(axis=1),1)
    # Distinct consequences sharing an antecedent must survive switching,
    # whereas their separate implications can have zero joint area.
    xfit=np.array([50.,50.]);yfit=np.array([0.,100.])
    score=core.scores(xfit,yfit,np.array([50.]),(3,0,1),False,"trapezoid")
    assert np.trapz(score[0,0],core.GRID)>0
    assert np.trapz(score[2,0],core.GRID)==0
    # Independent analytical benchmark for both positive and fallback scores.
    outcomes=np.array([0.,50.,100.])
    expected=((outcomes/100)**3+(1-outcomes/100)**3)/3
    for level in (0.,1.):
        raw=np.full((1,len(outcomes),len(core.GRID)),level)
        crps,mae,zero,density=core.evaluate(raw,outcomes)
        np.testing.assert_allclose(crps[0],expected,atol=5e-6)
        np.testing.assert_allclose(mae[0],abs(50-outcomes),atol=1e-10)
        np.testing.assert_array_equal(zero[0],np.full(len(outcomes),level==0))
    grid = np.linspace(0, 100, 5)
    score = np.array([[2, 0, 2, 0, 1], [1, 1, 1, 1, 1]])
    density = score / np.trapz(score, grid, axis=-1)[:, None]
    np.testing.assert_allclose(
        point_predictions(density, grid),
        [[150 / 3.5, 25, 50, 0, 50, 25, 75], [50, 50, 50, 0, 100, 0, 100]],
        atol=1e-10,
    )
    print("Geometry, logical boundaries, and defuzzification checks: PASS",flush=True)


def save_run(path,run):
    metrics,matched,densities,folds,choices,inner=run
    np.savez_compressed(path,metrics=metrics,matched=matched,densities=densities,folds=folds,
                        choices_json=np.array(json.dumps(choices,default=lambda v:v.item())),
                        inner_json=np.array(json.dumps(inner,default=lambda v:v.item())))


def load_run(path):
    with np.load(path,allow_pickle=False) as z:
        return (z["metrics"],z["matched"],z["densities"],z["folds"],
                json.loads(str(z["choices_json"])),json.loads(str(z["inner_json"])))


def summary(run):
    m=run[0]
    return np.column_stack((m[:,:,0].mean(axis=1),m[:,:,1].mean(axis=1),m[:,:,2].sum(axis=1)))


def export_runs(runs,codes):
    all_rows=[];paired=[];fold_summary=[]
    for shape in SHAPES:
        for name,_ in QUANTIFIERS:
            run=runs[(shape,name)];metrics,matched,densities,folds,choices,inner=run
            sums=summary(run)
            for i,model in enumerate(core.MODELS):
                all_rows.append((shape,name,model,*sums[i],matched[i].mean()))
                for fold in range(1,6):
                    ix=folds==fold
                    fold_summary.append((shape,name,model,fold,int(ix.sum()),
                                         metrics[i,ix,0].mean(),metrics[i,ix,1].mean(),
                                         int(metrics[i,ix,2].sum())))
            core.write_csv(OUT/f"{shape}_{name}_losses.csv",
                           ("model","iso3","fold","crps_normalized","absolute_error","zero_area","matched_crps"),
                           ((model,code,int(folds[j]),*metrics[i,j],matched[i,j])
                            for i,model in enumerate(core.MODELS) for j,code in enumerate(codes)))
            core.write_csv(OUT/f"{shape}_{name}_choices.csv",("fold","model","m","eta","tau"),choices)
            core.write_csv(OUT/f"{shape}_{name}_inner_folds.csv",("outer_fold","inner_fold","iso3"),
                           ((fold,k,codes[j]) for fold,k,j in inner))
            np.testing.assert_allclose(np.trapz(densities,core.GRID,axis=-1),1,atol=1e-10)
    for name,_ in QUANTIFIERS:
        tri=runs[("triangle",name)];trap=runs[("trapezoid",name)]
        np.testing.assert_array_equal(tri[3],trap[3])
        assert tri[5]==trap[5]
        for i,model in enumerate(core.MODELS):
            for j,code in enumerate(codes):
                paired.append((name,model,code,int(tri[3][j]),
                               tri[0][i,j,0],trap[0][i,j,0],trap[0][i,j,0]-tri[0][i,j,0],
                               tri[0][i,j,1],trap[0][i,j,1],trap[0][i,j,1]-tri[0][i,j,1]))
    core.write_csv(OUT/"summary.csv",("shape","quantifier","model","crps_normalized","mae_pp","zero_area","matched_crps"),all_rows)
    core.write_csv(OUT/"paired_losses.csv",("quantifier","model","iso3","fold","triangle_crps","trapezoid_crps","delta_crps","triangle_ae","trapezoid_ae","delta_ae"),paired)
    core.write_csv(OUT/"fold_summary.csv",("shape","quantifier","model","fold","n_test","crps_normalized","mae_pp","zero_area"),fold_summary)


def frozen_triangle_settings(runs,x,y,codes):
    rows=[];summaries=[]
    for name,confidence in QUANTIFIERS:
        original=runs[("triangle",name)]
        choices={(int(r[0]),r[1]):r[2:] for r in original[4]}
        loss=np.empty((len(core.MODELS),len(y),3))
        for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=core.SEED).split(x),1):
            for i,model in enumerate(core.MODELS):
                choice=choices[(fold,model)]
                setting=core.SETTINGS[0] if model=="Marginal" else tuple(choice)
                raw=core.scores(x[train],y[train],x[test],setting,confidence,"trapezoid")[i:i+1]
                crps,mae,zero,_=core.evaluate(raw,y[test])
                loss[i,test]=np.column_stack((crps[0],mae[0],zero[0]))
                rows.extend((name,model,codes[j],fold,*loss[i,j]) for j in test)
        for i,model in enumerate(core.MODELS):
            summaries.append((name,model,original[0][i,:,0].mean(),loss[i,:,0].mean(),
                              loss[i,:,0].mean()-original[0][i,:,0].mean(),
                              original[0][i,:,1].mean(),loss[i,:,1].mean(),int(loss[i,:,2].sum())))
    core.write_csv(OUT/"frozen_triangle_settings_losses.csv",("quantifier","model","iso3","fold","crps","ae","zero_area"),rows)
    core.write_csv(OUT/"frozen_triangle_settings_summary.csv",("quantifier","model","triangle_crps","trapezoid_crps","delta_crps","triangle_mae","trapezoid_mae","trapezoid_zero_area"),summaries)
    return summaries


def tables(runs):
    chunks=[]
    for name,caption in (("simple","Simple support quantifier"),("confidence","Conditional-confidence quantifier")):
        chunks.extend([r"\begin{table}[htbp]\centering",
                       r"\caption{"+caption+r": trapezoidal consequents; independently tuned nested cross-validation.}",
                       r"\label{tab:wdi-trap-"+name+"}",
                       r"\begin{tabular}{lrrr}\toprule Model & CRPS/100 & MAE (pp) & Zero area\\\midrule"])
        for model,value in zip(core.MODELS,summary(runs[("trapezoid",name)])):
            chunks.append(f"{model} & {value[0]:.5f} & {value[1]:.2f} & {int(value[2])} "+r"\\")
        chunks.append(r"\bottomrule\end{tabular}\end{table}")
    chunks.extend([r"\begin{table}[htbp]\centering",
                   r"\caption{Trapezoidal consequents: CRPS/100 at the settings selected for the switching model.}",
                   r"\label{tab:wdi-trap-matched}",
                   r"\begin{tabular}{lrr}\toprule Model & Simple & Conditional\\\midrule"])
    for i,model in enumerate(core.MODELS):
        chunks.append(f"{model} & {runs[('trapezoid','simple')][1][i].mean():.5f} & {runs[('trapezoid','confidence')][1][i].mean():.5f} "+r"\\")
    chunks.append(r"\bottomrule\end{tabular}\end{table}")
    (OUT/"experiment_results_trapezoid.tex").write_text("\n".join(chunks)+"\n",encoding="utf-8")
    delta=[]
    for name,_ in QUANTIFIERS:
        delta.extend([r"\begin{table}[htbp]\centering",
                      r"\caption{Consequent-shape comparison ("+name+r" quantifier). Each model and shape is independently tuned; negative differences favor trapezoids.}",
                      r"\label{tab:wdi-shape-"+name+"}",
                      r"\begin{tabular}{lrrr}\toprule Model & Triangle & Trapezoid & $\Delta$ CRPS/100\\\midrule"])
        for model,t,z in zip(core.MODELS,summary(runs[("triangle",name)]),summary(runs[("trapezoid",name)])):
            delta.append(f"{model} & {t[0]:.5f} & {z[0]:.5f} & {z[0]-t[0]:+.5f} "+r"\\")
        delta.append(r"\bottomrule\end{tabular}\end{table}")
    (OUT/"shape_comparison.tex").write_text("\n".join(delta)+"\n",encoding="utf-8")


def plots(runs,x,y):
    fig, ax = plt.subplots(figsize=(7.2, 3.25), layout="constrained")
    memberships = core.output_memberships(core.GRID, "trapezoid")
    colors = ("#0072B2", "#D55E00", "#009E73", "#9B4F86", "#8A6300")
    styles = ("-", "--", "-.", ":", (0, (5, 2, 1, 2)))
    for center, curve, color, style in zip(core.CENTERS, memberships.T, colors, styles):
        ax.plot(core.GRID, curve, color=color, linestyle=style, linewidth=2,
                label=f"{center}%")
    ax.set(xlabel="Access to clean cooking (% of population)",
           ylabel="Membership degree", xlim=(0, 100), ylim=(-.04, 1.08),
           xticks=core.CENTERS)
    ax.legend(title="Consequent center", ncol=5, frameon=False,
              loc="lower center", bbox_to_anchor=(.5, 1.01))
    fig.savefig(OUT / "consequent_shapes.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained",sharey=True)
    yy=np.arange(len(core.MODELS))
    for ax,(name,_) in zip(axes,QUANTIFIERS):
        for shape,dy,color in (("triangle",-.1,"#0072B2"),("trapezoid",.1,"#D55E00")):
            v=summary(runs[(shape,name)])[:,0]
            ax.scatter(v,yy+dy,label=shape,color=color,s=45)
        ax.set(yticks=yy,yticklabels=core.MODELS,xlabel="Mean outer-fold CRPS / 100 (lower is better)",title=name)
        ax.grid(axis="x",alpha=.25);ax.legend()
    axes[0].invert_yaxis()
    fig.savefig(OUT/"crps_comparison.pdf");plt.close(fig)
    selected=(x>=80)&(x<95)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    axes[0].scatter(x,y,s=12,alpha=.6)
    axes[0].set(xlabel="Electricity access (%)",ylabel="Clean cooking access (%)",title="Same 192 economies (2022)")
    for ax,shape in zip(axes[1:],SHAPES):
        for name,density in zip(core.MODELS,runs[(shape,"simple")][2]):
            ax.plot(core.GRID,density[selected].mean(axis=0),label=name)
        ax.set(xlabel="Clean cooking access (%)",ylabel="Mean out-of-fold density",title=shape+f"; 80 <= electricity < 95; n={selected.sum()}")
    axes[-1].legend(fontsize=7)
    fig.savefig(OUT/"predictive_densities_comparison.pdf");plt.close(fig)


def html_report(runs,frozen,provenance):
    content=["<!doctype html><html lang='cs'><meta charset='utf-8'><title>V3: porovnání konsekventů</title>",
             "<style>body{font:16px/1.6 system-ui;max-width:1150px;margin:40px auto;padding:0 20px;color:#18212b}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border-bottom:1px solid #ccd4db;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}img{width:100%;height:auto}code{background:#edf1f5;padding:2px 4px}h2{margin-top:36px}</style>",
             "<h1>Experiment v3: trojúhelníkové a lichoběžníkové konsekventy</h1>",
             "<p>Stejný zmrazený vzorek 192 ekonomik za rok 2022: přístup k elektřině → přístup k čistému vaření. Pět vnějších a tři vnitřní foldy, stejné rozdělení, seed 20261108, stejné vstupní fuzzy množiny i mřížka parametrů. Každý model se ladí samostatně pro každý tvar. Kritérium ladění je CRPS, nikoli MAE.</p>",
             "<p>Lichoběžníky mají stejné středy 0,25,50,75,100 a stejný poloměr podpory 25 jako původní trojúhelníky. Jádro má poloměr 12.5: <code>B=clip(2-2*abs(y-d)/25,0,1)</code>. Jejich maximum je všude jedna, ale součet členství není jedna. Zachováváme oba původní kvantifikátory; jejich vahám proto u lichoběžníků nepřisuzujeme kategorické pravděpodobnosti ani tvrzení, že se sčítají na jednu.</p>",
             "<p>Každý výsledný nezáporný score se stejně jako ve v3 normalizuje na hustotu. Nulová plocha znamená uniformní náhradní hustotu; ta je dále stejně jako ostatní hustoty smíšena s uniformní složkou 10⁻⁶. Počty těchto případů jsou uvedeny zvlášť. Nejde o nový test aproximační věty ani o důkaz kauzality.</p>",
             "<p><strong>Reprodukce původních tabulek v3 prošla:</strong> všechny výsledky trojúhelníkové varianty souhlasí po zaokrouhlení s uloženým článkem.</p>",
             "<object data='results/consequent_shapes.pdf' type='application/pdf' width='100%' height='470'><a href='results/consequent_shapes.pdf'>Srovnání tvarů konsekventů (PDF)</a></object>"]
    for name,_ in QUANTIFIERS:
        tri=summary(runs[("triangle",name)]);trap=summary(runs[("trapezoid",name)])
        content.append(f"<h2>{html.escape(name)} kvantifikátor: samostatné ladění modelů</h2><table><tr><th>Model</th><th>CRPS trojúh.</th><th>CRPS lichob.</th><th>Rozdíl CRPS</th><th>MAE trojúh.</th><th>MAE lichob.</th><th>Nulová plocha T/L</th></tr>")
        for model,t,z in zip(core.MODELS,tri,trap):
            content.append(f"<tr><td>{html.escape(model)}</td><td>{t[0]:.5f}</td><td>{z[0]:.5f}</td><td>{z[0]-t[0]:+.5f}</td><td>{t[1]:.2f}</td><td>{z[1]:.2f}</td><td>{int(t[2])}/{int(z[2])}</td></tr>")
        content.append("</table><p>Nižší CRPS a MAE jsou lepší. Záporný rozdíl znamená zlepšení s lichoběžníky. MAE je v procentních bodech.</p>")
        i=0;t=tri[i];z=trap[i]
        best=core.MODELS[int(trap[:,0].argmin())]
        content.append(f"<p>Switching: změna CRPS {100*(z[0]/t[0]-1):+.2f} %, změna MAE {z[1]-t[1]:+.2f} pp. Nejnižší CRPS mezi lichoběžníkovými modely má <strong>{best}</strong>. To samo o sobě neznamená statisticky prokázaný rozdíl.</p>")
        content.append("<h3>Stejné parametry jako switching model daného tvaru</h3><table><tr><th>Model</th><th>Triangle CRPS</th><th>Trapezoid CRPS</th></tr>")
        for i,model in enumerate(core.MODELS):
            content.append(f"<tr><td>{model}</td><td>{runs[('triangle',name)][1][i].mean():.5f}</td><td>{runs[('trapezoid',name)][1][i].mean():.5f}</td></tr>")
        content.append("</table>")
    content.append("<object data='results/crps_comparison.pdf' type='application/pdf' width='100%' height='470'><a href='results/crps_comparison.pdf'>Srovnání CRPS (PDF)</a></object><h2>Oddělení vlivu tvaru a přeladění</h2><p>Následující lichoběžníkové modely přebírají nastavení m, eta, tau z trojúhelníkové varianty pro tentýž model a fold. Neprobíhá další ladění na testu.</p><table><tr><th>Kvantifikátor</th><th>Model</th><th>Triangle CRPS</th><th>Trapezoid CRPS</th><th>Rozdíl</th><th>MAE T/L</th><th>Nulová plocha L</th></tr>")
    for name,model,t,z,delta,mae_t,mae_z,zero in frozen:
        content.append(f"<tr><td>{name}</td><td>{model}</td><td>{t:.5f}</td><td>{z:.5f}</td><td>{delta:+.5f}</td><td>{mae_t:.2f}/{mae_z:.2f}</td><td>{zero}</td></tr>")
    content.extend(["</table><object data='results/predictive_densities_comparison.pdf' type='application/pdf' width='100%' height='470'><a href='results/predictive_densities_comparison.pdf'>Prediktivní hustoty pro stejné výstupní řezy (PDF)</a></object>",
                    "<h2>Interpretace a omezení</h2><p>Rozšíření jader mění současně překrytí, fuzzy četnosti a hodnoty vah. Nejde o izolovanou změnu obrázku při zachování vah. Tvar nebyl dodatečně laděn podle testových výsledků; používáme jedinou předem stanovenou variantu s pokrytím jádry. Samostatně laděné a parametricky sjednocené modely odpovídají dvěma odlišným otázkám a jejich pořadí se může lišit.</p>",
                    "<p>Závěry platí pro tuto průřezovou úlohu a převod skóre na hustotu. Metriky s uniformním fallbackem je třeba číst společně s četností jeho použití. Pět foldů nemá nezávislé trénovací vzorky; neuvádíme nepodložené testy statistické významnosti. Indikátor čistého vaření je zčásti modelovaný.</p>",
                    "<p>Původní verze 3 zůstala beze změny. Výsledky po jednotlivých ekonomikách, všechny foldy, zvolené parametry a kontrolní součty jsou ve složce results.</p>",
                    "<h2>Reprodukce</h2><pre>python codes/compare_consequents.py\npython codes/compare_consequents.py --report-only</pre>",
                    "<pre>"+html.escape(json.dumps(provenance,indent=2))+"</pre></html>"])
    (ROOT/"comparison_report.html").write_text("\n".join(content),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only",action="store_true",help="Use validated checkpoints without refitting.")
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    checks()
    data=Path(__file__).parent/"wdi_2022_raw"
    rows=core.load_snapshot(data);assert len(rows)==192
    codes=[r[0] for r in rows];x,y=np.array([r[2:] for r in rows],dtype=float).T
    assert len(set(codes))==192 and np.all((x>=0)&(x<=100)) and np.all((y>=0)&(y<=100))
    core.write_csv(OUT/"snapshot.csv",("iso3","economy","electricity","clean_cooking"),rows)
    assert sha(OUT/"snapshot.csv")=="0da1b6dfd5469115f5c3299668be70c13179d8879b3762650628d34db97bd3fa"
    config=dict(core_sha256=sha(Path(core.__file__)),snapshot_sha256=sha(OUT/"snapshot.csv"),
                seed=core.SEED,settings=[list(s) for s in core.SETTINGS],grid_points=len(core.GRID),
                numpy=np.__version__,sklearn=sklearn.__version__)
    config_path=OUT/"run_config.json"
    if args.report_only:
        assert json.loads(config_path.read_text())==config,"Checkpoint configuration changed; refit required."
    else:
        config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    runs={}
    for shape in SHAPES:
        for name,confidence in QUANTIFIERS:
            checkpoint=OUT/f"{shape}_{name}_run.npz"
            run=load_run(checkpoint) if args.report_only else core.nested(x,y,confidence,shape)
            if not args.report_only:save_run(checkpoint,run)
            runs[(shape,name)]=run
            if shape=="triangle":
                actual=summary(run);expected=EXPECTED[name]
                np.testing.assert_allclose(actual[:,0],expected[:,0],atol=5.1e-6,rtol=0)
                np.testing.assert_allclose(actual[:,1],expected[:,1],atol=.0051,rtol=0)
                np.testing.assert_array_equal(actual[:,2],expected[:,2])
                print(f"Reproduced original {name} manuscript table: PASS",flush=True)
    fold_reference=runs[("triangle","simple")][3]
    for run in runs.values():np.testing.assert_array_equal(run[3],fold_reference)
    export_runs(runs,codes);frozen=frozen_triangle_settings(runs,x,y,codes)
    trapezoidal_runs = {name: runs[("trapezoid", name)] for name, _ in QUANTIFIERS}
    export_comparison(OUT, trapezoidal_runs, y, codes)
    tables(runs);plots(runs,x,y)
    provenance=dict(**config,python=sys.version,matplotlib=matplotlib.__version__,economies=len(rows),
                    raw_json_sha256={p.name:sha(p) for p in sorted(data.glob("*.json"))},
                    driver_sha256=sha(Path(__file__)),triangle_manuscript_reproduction="PASS",
                    fold_matching="PASS",density_normalization="PASS",
                    trapezoid="min(1, max(0, 2 - 2*abs(y-center)/25))")
    (OUT/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")
    html_report(runs,frozen,provenance)
    for name,_ in QUANTIFIERS:
        print(name,"trapezoid results:",summary(runs[("trapezoid",name)]),flush=True)
    print("All checks passed; results:",OUT,flush=True)


if __name__=="__main__":main()
