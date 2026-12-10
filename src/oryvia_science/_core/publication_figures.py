"""Source-bound, paginated publication figures for saved ORYVIA results.

This renderer does not fit a model, select significance thresholds or infer
causality. Main conservative intervals are envelopes over dependent settings.
All requested rows and fields are retained through explicit pagination.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import shutil
import textwrap
import warnings
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LAYOUTS = ("forest_table", "compact_forest", "effect_risk", "response_heatmap", "subgroup_support", "joint_contrasts")
ALIASES = {"Hap": "hap", "Pattern": "pattern", "OG": "og", "mean": "benefit_mean", "interval": "display_interval", "carrier": "carriers"}
PALETTES = {"natural": ("#267963", "#a4b4ac", "#695e95"), "accessible": ("#0072B2", "#777777", "#D55E00"), "gray": ("#292929", "#a3a3a3", "#666666")}
DEFAULT_WIDTH_MM = 183
DEFAULT_DPI = 600
STYLE_VERSION = "oryvia-publication-20261105.1"
FIGURE_GUIDANCE = [
    "https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/",
    "https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/",
]


def publication_rc(families):
    """Shared final-size typography for data figures; no statistical transforms."""
    return {"font.family":families,"font.sans-serif":families,"font.size":6.5,
            "axes.labelsize":6.5,"xtick.labelsize":6.5,"ytick.labelsize":6.5,
            "svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42,
            "axes.linewidth":.6,"axes.spines.right":False,"axes.spines.top":False,
            "axes.edgecolor":"#555555","axes.labelcolor":"#222222",
            "xtick.color":"#333333","ytick.color":"#333333","text.color":"#222222",
            "legend.frameon":False,"legend.fontsize":6.5,"axes.axisbelow":True,
            "axes.grid":False,"text.usetex":False,"axes.unicode_minus":True,"axes.formatter.use_mathtext":True,
            "xtick.major.size":2.6,"ytick.major.size":2.6,
            "xtick.major.width":.6,"ytick.major.width":.6,
            "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"}


def export_figure(fig, destination, prefix, dpi=600, include_tiff=True):
    """Keep identical physical geometry and data in every requested format."""
    destination=Path(destination)
    fig.savefig(destination/(prefix+".png"),dpi=dpi)
    fig.savefig(destination/(prefix+".svg"))
    fig.savefig(destination/(prefix+".pdf"))
    if include_tiff:
        fig.savefig(destination/(prefix+".tiff"),dpi=dpi,pil_kwargs={"compression":"tiff_lzw"})
    return ["png","svg","pdf"]+(["tiff"] if include_tiff else [])

LABELS = {
 "simple_em_envelope": ["SIMPLE/EM 区间包络", "SIMPLE/EM 區間包絡", "SIMPLE/EM envelope", "Enveloppe SIMPLE/EM", "Envolvente SIMPLE/EM", "SIMPLE/EM inguratzailea", "Envolupant SIMPLE/EM"],
 "saved_single_trait_posterior": ["已保存单性状后验", "已保存單性狀後驗", "Saved single-trait posterior", "Posterior univarié enregistré", "Posterior univariante guardado", "Ezaugarri bakarreko posterior gordea", "Posterior univariant desat"],
 "hap": ["Hap成员", "Hap成員", "Hap members", "Membres Hap", "Miembros Hap", "Hap kideak", "Membres Hap"], "og": ["OG"]*7, "pattern": ["Pattern"]*7,
 "forest_table": ["效应区间与行表", "效應區間與列對齊表", "Effects and aligned table", "Effets et tableau aligné", "Efectos y tabla alineada", "Efektuak eta taula lerrokatua", "Efectes i taula alineada"],
 "compact_forest": ["紧凑效应区间", "緊湊效應區間", "Compact effect intervals", "Intervalles d’effet compacts", "Intervalos de efecto compactos", "Efektu-tarte trinkoak", "Intervals d’efecte compactes"],
 "effect_risk": ["效应与从属风险摘要", "效應與從屬風險摘要", "Effects and dependent risk summaries", "Effets et résumés de risque dépendants", "Efectos y riesgo dependiente", "Efektuak eta menpeko arrisku-laburpenak", "Efectes i risc dependent"],
 "response_heatmap": ["已保存的标准化响应", "已保存的標準化響應", "Saved standardized responses", "Réponses standardisées enregistrées", "Respuestas estandarizadas guardadas", "Gordetako erantzun estandarizatuak", "Respostes estandarditzades desades"],
 "subgroup_support": ["亚群材料支持", "亞群材料支持", "Subgroup material support", "Matériaux par sous-groupe", "Materiales por subgrupo", "Azpitaldeko materialen euskarria", "Materials per subgrup"],
 "joint_contrasts": ["联合后验条件差异", "聯合後驗條件差異", "Joint posterior condition contrasts", "Contrastes de conditions a posteriori joints", "Contrastes conjuntos a posteriori", "Baldintzen baterako ondorengo kontrasteak", "Contrastos conjunts a posteriori"],
 "effect": ["有利效应（表型标度）", "有利效應（表型尺度）", "Favourable effect (trait scale)", "Effet favorable (échelle du phénotype)", "Efecto favorable (escala del fenotipo)", "Aldeko efektua (fenotipoaren eskalea)", "Efecte favorable (escala del fenotip)"],
 "count": ["观测材料数", "觀測材料數", "Observed materials", "Matériaux observés", "Materiales observados", "Behatutako materialak", "Materials observats"],
 "carrier_n": ["携带", "攜帶", "Carriers", "Porteurs", "Portadores", "Eramaileak", "Portadors"],
 "noncarrier_n": ["非携带", "非攜帶", "Noncarriers", "Non-porteurs", "No portadores", "Eramaile ez diranak", "No portadors"],
 "carriers": ["携带 n", "攜帶 n", "Carrier n", "Porteurs n", "Portadores n", "Eramaileen n", "Portadors n"],
 "noncarriers": ["非携带 n", "非攜帶 n", "Noncarrier n", "Non-porteurs n", "No portadores n", "Eramaile ez diranen n", "No portadors n"],
 "risk": ["后验风险", "後驗風險", "Posterior risk", "Risque a posteriori", "Riesgo a posteriori", "Ondorengo arriskua", "Risc a posteriori"],
 "loo_max_abs_change": ["LOO变化", "LOO變化", "LOO change", "Variation LOO", "Cambio LOO", "LOO aldaketea", "Canvi LOO"],
 "within_group_fixed_covariance_information": ["组内设计信息", "組內設計資訊", "Within-group design information", "Information du plan intragroupe", "Información del diseño intragrupo", "Talde barruko diseinu-informazinoa", "Informació del disseny intragrup"],
 "benefit_mean": ["保存均值", "保存均值", "Saved mean", "Moyenne enregistrée", "Media guardada", "Gordetako batezbestekoa", "Mitjana desada"],
 "mean": ["差异均值", "差異均值", "Contrast mean", "Moyenne du contraste", "Media del contraste", "Kontrastearen batezbestekoa", "Mitjana del contrast"],
 "lfsr": ["局部方向错误率", "局部方向錯誤率", "Local false sign rate", "Taux local d’erreur de signe", "Tasa local de signo falso", "Zeinu faltsuaren tokiko tasea", "Taxa local de signe fals"],
 "display_interval": ["保存区间", "保存區間", "Saved interval", "Intervalle enregistré", "Intervalo guardado", "Gordetako tartea", "Interval desat"],
 "standardized": ["保存中心与SD的列内 z", "保存中心與SD的欄內 z", "Within-trait z, saved centre and SD", "z par phénotype, centre et SD enregistrés", "z por fenotipo, centro y SD guardados", "Fenotipo barruko z, gordetako zentroa eta SD", "z per fenotip, centre i SD desats"],
 "missing": ["缺失 / 不可估", "缺失 / 不可估", "Missing / not estimable", "Manquant / non estimable", "Falta / no estimable", "Falta / ezin estimau", "Falta / no estimable"],
}
LOCALES = {"zhHans":0, "zh-Hans":0, "zhHant":1, "zh-Hant":1, "en":2, "fr":3, "es":4, "eu-BI":5, "ca":6}


def _plain(value: Any) -> Any:
    if isinstance(value, dict): return {str(k): _plain(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    if hasattr(value, "item"): return _plain(value.item())
    return value


def _json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf8")).hexdigest()


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _label(key: str, locale: str) -> str:
    return LABELS.get(key, [key]*7)[LOCALES.get(locale,2)]


def _list(value: Any) -> list[str]:
    if value is None or value == "": return []
    return [str(x) for x in value] if isinstance(value,(list,tuple)) else [str(value)]


def _selected(row: dict, options: dict) -> bool:
    for field in ("trait", "pattern", "contrast_id"):
        selected = _list(options.get(field))
        if selected and str(row.get(field,"")) not in selected: return False
    identities = options.get("selection")
    if identities:
        if not isinstance(identities,list) or not all(isinstance(x,dict) for x in identities): raise ValueError("selection must be a list of row identities")
        keys = {"pattern", "trait", "model", "group", "contrast_id"}
        def matches(identity):
            usable = {k:v for k,v in identity.items() if k in keys and v is not None and v != ""}
            # Conservative refers to the dependent-settings display, never to
            # a new saved joint model.
            if usable.get("model") == "conservative": usable.pop("model")
            return bool(usable) and all(str(row.get(k,"")) == str(v) for k,v in usable.items())
        if not any(matches(x) for x in identities): return False
    return True


def _normal_options(options: dict | None) -> dict:
    out = copy.deepcopy(options or {})
    out.setdefault("layout", "forest_table"); out.setdefault("model", "conservative")
    out.setdefault("limit",10); out.setdefault("width_mm",DEFAULT_WIDTH_MM); out.setdefault("dpi",DEFAULT_DPI)
    out.setdefault("locale","en"); out.setdefault("palette","natural")
    out.setdefault("include_tiff",True);out.setdefault("interval_caps",True);out.setdefault("marker","circle")
    if out["layout"] not in LAYOUTS: raise ValueError("Unknown publication layout")
    if out["model"] not in ("conservative","SIMPLE","EM","SUPPLIED_V"): raise ValueError("Unknown saved model setting")
    if isinstance(out["limit"],bool) or not isinstance(out["limit"],int) or not 1<=out["limit"]<=30: raise ValueError("limit is rows per page and must be an integer from 1 to 30")
    if out["width_mm"] not in (89,183) or out["dpi"] not in (300,600): raise ValueError("Use width_mm 89 or 183 and dpi 300 or 600")
    if out["palette"] not in PALETTES: raise ValueError("Unknown figure palette")
    if not isinstance(out["include_tiff"],bool) or not isinstance(out["interval_caps"],bool):raise ValueError("Export and interval-cap choices must be booleans")
    if out["marker"] not in ("circle","square"):raise ValueError("Use a circle or square effect marker")
    fields=out.get("fields")
    if fields is None:
        fields={"forest_table":["carriers","noncarriers"],"compact_forest":[],"effect_risk":["risk","loo_max_abs_change"],"response_heatmap":[],"subgroup_support":["carrier_n","noncarrier_n"],"joint_contrasts":[]}[out["layout"]]
    if not isinstance(fields,list) or len(fields)>30 or not all(isinstance(f,str) and len(f)<=120 for f in fields): raise ValueError("fields must be a list of source field names, at most 30")
    out["fields"] = list(dict.fromkeys(ALIASES.get(f,f) for f in fields))
    if out["layout"]=="subgroup_support":out["fields"]=[{"carriers":"carrier_n","noncarriers":"noncarrier_n"}.get(f,f) for f in out["fields"]]
    if out["layout"]=="joint_contrasts":out["fields"]=[{"benefit_mean":"mean","risk":"lfsr"}.get(f,f) for f in out["fields"]]
    if out["layout"] == "effect_risk" and "risk" not in out["fields"]: out["fields"].insert(0,"risk")
    for k in ("title","note"):
        if len(str(out.get(k,"")))>2000: raise ValueError(k+" exceeds 2000 characters")
    highlight=out.get("highlight_selection",[])
    if not isinstance(highlight,list) or len(highlight)>3 or not all(isinstance(x,dict) for x in highlight):raise ValueError("highlight_selection permits at most three source identities and does not filter rows")
    return out


def _main_row(source: dict, model: str, index: int) -> dict:
    row=copy.deepcopy(source); row["source_row_index"]=index; row["source_table"]="pattern_rows"
    row["display_model"]=model
    if model == "conservative":
        row["display_mean"]=row.get("benefit_mean"); row["display_lower"]=row.get("benefit_q05"); row["display_upper"]=row.get("benefit_q95")
        row["display_interval_scope"]=row.get("posterior_summary_scope", "saved_main_summary; uncertainty_definition_requires_source")
    else:
        posterior=next((p for p in row.get("model_posteriors",[]) if p.get("model")==model),None)
        row["display_mean"]=posterior.get("benefit_mean") if posterior else None;row["display_lower"]=posterior.get("benefit_q05") if posterior else None;row["display_upper"]=posterior.get("benefit_q95") if posterior else None
        row["display_risk"]=posterior.get("risk") if posterior else None;row["display_credible_mass"]=posterior.get("credible_mass") if posterior else None
        for key in ("lfsr","posterior_sd","prob_benefit_gt_delta"):
            row["display_"+key]=posterior.get(key) if posterior else None
        row["display_point_mass_at_zero"]=posterior.get("pointmass") if posterior else None
        row["display_interval_scope"]="saved_model_specific_posterior_credible_interval" if posterior else "missing_model_specific_posterior"
    row["display_statistic_source"]="saved pattern summary" if model=="conservative" else "model_posteriors."+model
    complete=all(_finite(row.get(k)) for k in ("display_mean","display_lower","display_upper"))
    if complete and row["display_lower"]>row["display_upper"]: raise ValueError("Saved interval has lower greater than upper")
    row["display_status"]="saved" if complete else "missing_or_not_estimable"
    row["display_interval"]=[row.get("display_lower"),row.get("display_upper")]
    row["source_row_key"]=_json({"pattern":row.get("pattern"),"trait":row.get("trait"),"source_row_index":index})
    return row


def prepare_publication_data(result: dict, modules: dict | None, options: dict | None) -> dict:
    """Validate scientific inputs and selection without importing plotting code."""
    opts=_normal_options(options); layout=opts["layout"]; modules=modules or {}; raw=result.get("pattern_rows",[])
    if not isinstance(raw,list): raise ValueError("pattern_rows must be a source table")
    identities=[(r.get("pattern"),r.get("trait")) for r in raw]
    if len(identities)!=len(set(identities)): raise ValueError("Main source must contain unique Pattern×trait rows, not expanded aliases")
    rows=[]; groups=[]; missing=[]; source_name="pattern_rows"
    if layout in ("forest_table","compact_forest","effect_risk"):
        rows=[_main_row(r,opts["model"],i) for i,r in enumerate(raw) if _selected(r,opts)]
        for trait in dict.fromkeys(r.get("trait","") for r in rows):
            rr=[r for r in rows if r.get("trait","")==trait]
            rr.sort(key=lambda r:(float(r["rank"]) if _finite(r.get("rank")) else math.inf,r["source_row_index"]))
            groups.append({"key":str(trait),"trait":trait,"rows":rr})
    elif layout == "response_heatmap":
        response=result.get("moduleOutputs",{}).get("response",{})
        if opts["model"]!="conservative": raise ValueError("Saved response matrix describes the main summary; model-specific response matrices are unavailable")
        if response.get("scale_mode")!="standardized" or response.get("status")!="complete": raise ValueError("Saved standardized response matrix with its original centre and SD is required")
        pats=response.get("patterns",[]); traits=response.get("traits",[]); matrix=response.get("posterior_benefit_matrix",[])
        centers=response.get("centering",[]); scales=response.get("scaling",[])
        if len(matrix)!=len(pats) or len(centers)!=len(traits) or len(scales)!=len(traits) or any(len(row)!=len(traits) for row in matrix): raise ValueError("Saved response matrix dimensions are inconsistent")
        if any(not _finite(s) or s<=0 for s in scales) or any(not _finite(c) for c in centers): raise ValueError("Saved response scaling must be finite and positive")
        # No new sample selection or scaling is estimated here.
        for i,p in enumerate(pats):
            for j,t in enumerate(traits):
                base={"pattern":p,"trait":t}
                if not _selected(base,opts):continue
                value=matrix[i][j]; finite=_finite(value)
                original=next((r for r in raw if r.get("pattern")==p and r.get("trait")==t),{})
                row={**copy.deepcopy(original),**base,"original_value":value if finite else None,"column_standardized_mean":(value-centers[j])/scales[j] if finite else None,"column_center":centers[j],"column_sd":scales[j],"display_status":"saved" if finite else "missing_or_not_estimable","source_table":"moduleOutputs.response.posterior_benefit_matrix","source_row_index":i*len(traits)+j,"source_row_key":_json(base),"scope":response.get("scope"),"standardization_scope":"replay_saved_complete_pattern_center_and_sample_sd; no new normalization", "display_model":"conservative"}
                rows.append(row)
        groups=[{"key":"response","rows":rows,"patterns":list(dict.fromkeys(r["pattern"] for r in rows)),"traits":list(dict.fromkeys(r["trait"] for r in rows))}]
        source_name="moduleOutputs.response.posterior_benefit_matrix"
    else:
        name=layout; out=modules.get(name,{})
        if out.get("status")!="complete" or not isinstance(out.get("rows"),list): raise ValueError("Completed saved "+name+" results are required; "+str(out.get("reason") or out.get("status") or "source missing"))
        source_name="modules."+name+".rows"
        for i,r in enumerate(out["rows"]):
            if not _selected(r,opts): continue
            if layout=="joint_contrasts" and opts["model"]!="conservative" and r.get("model")!=opts["model"]:continue
            row=copy.deepcopy(r);row.update(source_table=source_name,source_row_index=i,source_row_key=_json({k:r.get(k) for k in ("pattern","trait","group","model","contrast_id")}))
            if layout=="joint_contrasts":
                if r.get("model") not in ("SIMPLE","EM","SUPPLIED_V"): raise ValueError("Joint contrasts require an actual saved SIMPLE, EM or SUPPLIED_V model")
                if not r.get("unit"): raise ValueError("Joint contrast unit must be saved explicitly")
                complete=all(_finite(r.get(k)) for k in ("mean","lower","upper"))
                if complete and r["lower"]>r["upper"]:raise ValueError("Saved contrast interval is reversed")
                row.update(display_mean=r.get("mean"),display_lower=r.get("lower"),display_upper=r.get("upper"),display_interval=[r.get("lower"),r.get("upper")],display_interval_scope="saved_joint_model_specific_credible_interval")
            else:
                complete=all(_finite(r.get(k)) and r[k]>=0 and int(r[k])==r[k] for k in ("carrier_n","noncarrier_n"))
                if not complete and any(_finite(r.get(k)) and (r[k]<0 or int(r[k])!=r[k]) for k in ("carrier_n","noncarrier_n")):raise ValueError("Support counts must be non-negative integers")
            row["display_status"]="saved" if complete else "missing_or_not_estimable";rows.append(row)
        if layout=="joint_contrasts":
            for contrast,unit in dict.fromkeys((r.get("contrast_id"),r.get("unit")) for r in rows):
                rr=[r for r in rows if r.get("contrast_id")==contrast and r.get("unit")==unit]
                if len({(r.get("pattern"),r.get("model")) for r in rr})!=len(rr):raise ValueError("Duplicate saved joint contrast units")
                groups.append({"key":str(contrast)+" · "+str(unit),"contrast_id":contrast,"unit":unit,"rows":rr,"patterns":list(dict.fromkeys(r.get("pattern") for r in rr)),"models":list(dict.fromkeys(r.get("model") for r in rr))})
        else:
            for trait in dict.fromkeys(r.get("trait","") for r in rows):groups.append({"key":str(trait),"trait":trait,"rows":[r for r in rows if r.get("trait","")==trait]})
    if not rows:raise ValueError("No source rows match the explicit selection")
    if len(rows)>100000:raise ValueError("Requested source exceeds 100000 records; split by explicit scientific groups")
    for row in rows:
        row["highlighted"]=any(all(str(row.get(k,""))==str(v) for k,v in identity.items() if k in {"pattern","trait","group","model","contrast_id"} and v is not None and v!="" and not(k=="model" and v=="conservative")) for identity in opts.get("highlight_selection",[]))
    actual_fields=set().union(*(set(r) for r in rows))
    if any(r.get("members") for r in rows):actual_fields.add("hap")
    if any(r.get("display_model") for r in rows):actual_fields.add("model")
    missing=[f for f in opts["fields"] if f not in actual_fields]
    rules={"filters":{k:opts.get(k) for k in ("trait","pattern","contrast_id","model","selection") if opts.get(k) is not None},"ordering":"saved within-trait rank then source order for main; original saved order elsewhere","pagination":"all selected records retained; limit is rows or unique patterns per page, not truncation","field_pagination":"all requested fields retained in batches of at most three columns","source_record_count":len(raw) if source_name=="pattern_rows" else (len(matrix)*len(traits) if layout=="response_heatmap" else len(out["rows"])),"selected_record_count":len(rows),"excluded_by_explicit_selection_count":(len(raw) if source_name=="pattern_rows" else (len(matrix)*len(traits) if layout=="response_heatmap" else len(out["rows"]))) - len(rows),"missing_display_count":sum(r["display_status"]!="saved" for r in rows),"requested_fields":opts["fields"],"unavailable_fields_display_as_missing":missing,"unit":"unique Pattern×trait for main; saved joint Pattern×contrast×model; support Pattern×trait×group; saved response cell"}
    return {"options":opts,"rows":rows,"groups":groups,"selection_rules":rules,"source_table":source_name,"source_rows_sha256":_sha(rows)}


def _format(value: Any) -> str:
    if value is None:return "—"
    if isinstance(value,bool):return "True" if value else "False"
    if _finite(value):
        if value == 0:return "0"
        if isinstance(value,int):return str(value)
        text = f"{float(value):.3g}"
        if "e" in text.lower():
            mantissa, power = text.lower().split("e")
            superscript = str(int(power)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
            return f"{mantissa} × 10{superscript}"
        return text
    if isinstance(value,(dict,list,tuple)):return "; ".join(_format(v) for v in value) if not isinstance(value,dict) else _json(value)
    return str(value)


def _field_value(row:dict,field:str):
    if field=="hap" and row.get("members"):return row["members"]
    if field=="model":return row.get("model",row.get("display_model"))
    display={"benefit_mean":"display_mean","benefit_q05":"display_lower","benefit_q95":"display_upper","risk":"display_risk","credible_mass":"display_credible_mass","lfsr":"display_lfsr","posterior_sd":"display_posterior_sd","point_mass_at_zero":"display_point_mass_at_zero","pointmass":"display_point_mass_at_zero","prob_benefit_gt_delta":"display_prob_benefit_gt_delta"}
    key=display.get(field)
    return row[key] if key and key in row else row.get(field)


def _wrap(value: Any, width: int) -> str:
    text=_format(value)
    if ";" in text or "," in text:
        text=text.replace(";","; ").replace(",",", ")
    return "\n".join(textwrap.wrap(text,width=max(5,width),break_long_words=True,break_on_hyphens=False)) or "—"


def _legend(data: dict, result: dict) -> str:
    layout=data["options"]["layout"]; rows=data["rows"]; model=data["options"]["model"]
    common="All explicitly selected records are included through pagination. Missing or non-estimable values are retained and marked; no value is filled with zero. Source data and selection rules accompany the figure. Pattern is the unique carrier design; all shared Hap members are shown when available and are not separately identifiable. Figures summarize adjusted associations, not causal or mechanistic evidence."
    if layout in ("forest_table","compact_forest","effect_risk"):
        mass=sorted(set(float(_field_value(r,"credible_mass")) for r in rows if _finite(_field_value(r,"credible_mass"))))
        scope=("The conservative display uses the minimum saved favourable mean, minimum lower quantile and maximum upper quantile over dependent SIMPLE/EM settings. Its whisker is a credible-interval envelope across settings, not a third posterior or a frequentist confidence interval." if model=="conservative" and _simple_em_summary(rows) else "Points and whiskers use the saved posterior mean and quantile interval; the actual model and uncertainty definition are retained per source row. A single SUPPLIED_V posterior is not a SIMPLE/EM envelope.")
        specific=f"Displayed setting: {model}. Saved nominal posterior interval probability levels: {mass or 'not available'}. Each trait has its own original measurement scale; positive values follow the saved favourable direction. Genetic effect_unit describes the genotype contrast and is not a declared phenotype measurement unit. Carrier counts are observed materials, not independent biological replication. Posterior risk is the saved probability P(B <= delta), with each row's saved delta; LOO sensitivity is a dependent summary of the same data. Neither provides independent confirmation, BH-adjusted P values or additional votes. {scope}"
    elif layout=="joint_contrasts":specific="Each actual saved model column uses its own joint mixture posterior contrast mean and quantile interval, with the saved credible_mass and declared common unit. Within-condition and between-mixture covariance were used by the source analysis. SUPPLIED_V uses the supplied correlation for the corresponding effect. When both SIMPLE and EM are present, they are dependent settings and remain separate; no pooled or conservative joint posterior is created."
    elif layout=="subgroup_support":specific="Bars show observed carrier and noncarrier material counts within each saved trait and group. These counts describe design support, not a fitted subgroup-specific effect or independent replication. Any displayed fixed-covariance information remains a design diagnostic."
    else:specific="Heatmap cells replay (saved original favourable mean − saved trait centre) / saved trait SD. The renderer estimates no new normalization and uses the saved complete-pattern reference set. Original values, centres and SD are supplied per cell. The scale describes relative response geometry, not absolute resistance across traits, pathways or independent validation. Missing cells are gray."
    note=str(data["options"].get("note") or "")
    return _label(layout,data["options"]["locale"])+"\n\n"+specific+"\n\n"+common+("\n\nUser-supplied note (interpretation not verified): "+note if note else "")+"\n\nSource run: "+str(result.get("run_id") or "unspecified")+"\n"


def _simple_em_summary(rows: list[dict]) -> bool:
    """Name the two-setting envelope only when both settings exist for every row."""
    return bool(rows) and all({"SIMPLE", "EM"} == {p.get("model") for p in r.get("model_posteriors", [])} for r in rows)


def _summary_label(rows: list[dict], locale: str) -> str:
    if _simple_em_summary(rows):
        return _label("simple_em_envelope", locale)
    models = sorted({str(p["model"]) for r in rows for p in r.get("model_posteriors", []) if p.get("model")})
    if len(models) == 1:
        return models[0]
    return _label("saved_single_trait_posterior", locale) if not models else " / ".join(models)


def _fonts(options:dict, texts:list[str]):
    from matplotlib import font_manager
    paths=[]
    explicit=options.get("font_path")
    if explicit:
        p=Path(explicit)
        if not p.is_file():raise ValueError("Declared font file is unavailable")
        paths.append(p)
    for name in ("NotoSans-Regular.ttf","NotoSansSC-Regular.ttf"):
        p=HERE/"assets"/"fonts"/name
        if p.is_file() and p not in paths:paths.append(p)
    families=[]; coverage=set(); details=[]
    for p in paths:
        font_manager.fontManager.addfont(str(p));families.append(font_manager.FontProperties(fname=str(p)).get_name());coverage.update(font_manager.get_font(str(p)).get_charmap())
        details.append({"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    fallback=font_manager.findfont("DejaVu Sans");coverage.update(font_manager.get_font(fallback).get_charmap());families.append("DejaVu Sans")
    required={ord(c) for text in texts for c in text if not c.isspace() and c not in "$"}
    missing=sorted(required-coverage)
    if missing:raise ValueError("Available fonts do not cover requested glyphs: "+", ".join("U+"+format(c,"04X") for c in missing[:15]))
    return families,{"families":families,"files":details,"missing_glyphs":[],"font_size_pt":6.5,"floor_pt":5}


def _aligned_table_rows(rows:list[dict],patterns:list[str],fields:list[str],category:str) -> list[dict]:
    output=[]
    for pattern in patterns:
        rr=[r for r in rows if r["pattern"]==pattern];row={}
        for f in fields:
            values=[_field_value(r,f) for r in rr]
            row[f]=values[0] if values and all(v==values[0] for v in values) else "; ".join(str(r.get(category,""))+": "+_format(_field_value(r,f)) for r in rr)
        output.append(row)
    return output


def _row_height(rows:list[dict],fields:list[str],labels:list[str],wrap_width:int=14,label_wrap:int=12) -> float:
    lines=[len(_wrap(_field_value(r,f),wrap_width).splitlines()) for r in rows for f in fields]+[len(_wrap(p,label_wrap).splitlines()) for p in labels]
    # Noto CJK fallback has a larger line box than the nominal point size.
    # This physical allowance preserves multiline labels at 6.5 pt.
    return max(5.5,max(lines or [1])*4.6)


def _row_chunks(rows,fields,labels,wrap_width,label_wrap,limit):
    """Paginate in source order while minimizing the total printed page height.

    Each page uses its own longest label, rather than inheriting the longest Hap
    list in the entire selection. The fixed 40 mm header/footer and 126 mm row
    budget come from the existing physical-size contract, not scientific data.
    """
    heights=[_row_height([r],fields,[label],wrap_width,label_wrap) for r,label in zip(rows,labels)]
    if any(h>126 for h in heights):raise ValueError("A selected field exceeds a full page at readable font size; use a shorter display field")
    n=len(rows);cost=[(0.,0)]*(n+1);next_end=[n]*(n+1)
    for start in range(n-1,-1,-1):
        best=(math.inf,math.inf);highest=0.
        for end in range(start+1,min(n,start+limit)+1):
            highest=max(highest,heights[end-1]);row_area=(end-start)*highest
            if row_area>126:break
            candidate=(40+row_area+cost[end][0],1+cost[end][1])
            if candidate<best:best=candidate;next_end[start]=end
        cost[start]=best
    start=0
    while start<n:
        end=next_end[start]
        yield start,end,max(heights[start:end])
        start=end


def _page_plan(data:dict) -> list[dict]:
    opts=data["options"];layout=opts["layout"];limit=opts["limit"];fields=opts["fields"]
    batch_size=(1 if layout=="joint_contrasts" else 2) if opts["width_mm"]==89 else 3
    batches=[fields[i:i+batch_size] for i in range(0,len(fields),batch_size)] or [[]]
    label_wrap=14 if layout=="subgroup_support" else (18 if opts["width_mm"]==183 else 12)
    pages=[]
    for group in data["groups"]:
        if layout in ("joint_contrasts","response_heatmap"):
            patterns=group["patterns"]
            traits=group.get("traits",[]);per_columns=4 if opts["width_mm"]==89 else 10
            column_batches=[traits[i:i+per_columns] for i in range(0,len(traits),per_columns)] if traits else [[]]
            for columns in column_batches:
                scoped=[r for r in group["rows"] if not columns or r.get("trait") in columns]
                for fieldset in batches:
                    wrap_width=9 if opts["width_mm"]==89 or layout=="joint_contrasts" else {1:32,2:20}.get(len(fieldset),14)
                    table_rows=_aligned_table_rows(scoped,patterns,fieldset,"model" if layout=="joint_contrasts" else "trait")
                    for start,end,row_mm in _row_chunks(table_rows,fieldset,patterns,wrap_width,label_wrap,limit):
                        selected=patterns[start:end];kept=[r for r in scoped if r["pattern"] in selected]
                        pages.append({"group":group,"rows":kept,"patterns":selected,"traits":columns,"fields":fieldset,"range_start":start+1,"range_end":end,"row_height_mm":row_mm,"effective_rows_per_page":end-start,"table_wrap_width":wrap_width,"label_wrap_width":label_wrap})
        else:
            for fieldset in batches:
                wrap_width=9 if opts["width_mm"]==89 else {1:32,2:20}.get(len(fieldset),14)
                labels=[str(r.get("pattern",""))+" / "+str(r.get("group","")) if layout=="subgroup_support" else str(r.get("pattern","")) for r in group["rows"]]
                for start,end,row_mm in _row_chunks(group["rows"],fieldset,labels,wrap_width,label_wrap,limit):
                    pages.append({"group":group,"rows":group["rows"][start:end],"fields":fieldset,"range_start":start+1,"range_end":end,"row_height_mm":row_mm,"effective_rows_per_page":end-start,"table_wrap_width":wrap_width,"label_wrap_width":label_wrap})
    return pages


def _limits(rows: list[dict], keys=("display_lower","display_upper")) -> tuple[float,float]:
    values=[float(r[k]) for r in rows for k in keys if _finite(r.get(k))]+[0.0]
    lo,hi=min(values),max(values);pad=(hi-lo)*.09 if hi>lo else max(abs(lo)*.1,1.0)
    return lo-pad,hi+pad


def _row_table(ax, rows:list[dict], fields:list[str], locale:str, colour:str,wrap_width:int=14):
    ax.set_xlim(0,len(fields) or 1); ax.set_ylim(len(rows)-.5,-.5);ax.axis("off")
    ax.plot([0,len(fields)],[-.5,-.5],color="#8a8a8a",linewidth=.45,clip_on=False)
    ax.plot([0,len(fields)],[len(rows)-.5,len(rows)-.5],color="#b7b7b7",linewidth=.4,clip_on=False)
    for j,field in enumerate(fields):
        ax.text(j+.5,1.025,_wrap(_label(field,locale),wrap_width),transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=6.5,color="#222222",linespacing=1.2)
        numeric=all(_field_value(row,field) is None or _finite(_field_value(row,field)) for row in rows)
        for i,row in enumerate(rows):ax.text(j+.78 if numeric else j+.5,i,_wrap(_field_value(row,field),wrap_width),ha="right" if numeric else "center",va="center",fontsize=6.5,color=colour,linespacing=1.25)


def _forest(ax, rows:list[dict], locale:str, colour:str, xlim:tuple, ylabel=True, options=None):
    options=options or {};marker="s" if options.get("marker")=="square" else "o"
    ax.set_ylim(len(rows)-.5,-.5);ax.set_xlim(*xlim);ax.set_yticks(range(len(rows)))
    labels=[_wrap(r.get("pattern",""),18 if options.get("width_mm",183)==183 else 12) for r in rows]
    ax.set_yticklabels(labels if ylabel else [],fontsize=6.5);ax.tick_params(axis="y",length=0,pad=4)
    ax.axvline(0,color="#b5b5b5",linewidth=.6,linestyle=(0,(3,3)),zorder=0)
    for i,r in enumerate(rows):
        if r["display_status"]=="saved":
            ax.plot([r["display_lower"],r["display_upper"]],[i,i],color=colour,linewidth=1.1,solid_capstyle="butt",zorder=2)
            if options.get("interval_caps",True):ax.vlines([r["display_lower"],r["display_upper"]],i-.10,i+.10,color=colour,linewidth=.65,zorder=2)
            ax.plot(r["display_mean"],i,marker=marker,markersize=4.3 if r.get("highlighted") else 3.6,color=colour,markeredgecolor="#222222" if r.get("highlighted") else "white",markeredgewidth=.7 if r.get("highlighted") else .45,linestyle="none",zorder=3)
        else:ax.text(.5,i,_label("missing",locale),transform=ax.get_yaxis_transform(),ha="center",va="center",fontsize=6.5,color="#777777")
    ax.tick_params(axis="x",labelsize=6.5,length=2.2,width=.6);ax.spines[["left","right","top"]].set_visible(False);ax.spines["bottom"].set_linewidth(.6)
    # ScalarFormatter draws a scientific exponent at 70% of this text size.
    # Keep the exponent above the 5 pt rendered-glyph floor, rather than
    # weakening PDF QA or changing the saved effect units to hide the issue.
    ax.xaxis.get_offset_text().set_fontsize(8.)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    formatter = ax.xaxis.get_major_formatter()
    formatter.set_locs(ax.get_xticks())
    # The axis title and the multiplier share the same baseline by default.
    # Give the multiplier its own line at its actual printed point size.
    label_pad = 4 + (ax.xaxis.get_offset_text().get_fontsize() + 3 if formatter.get_offset() else 0)
    ax.set_xlabel(_label("effect",locale),fontsize=6.5,labelpad=label_pad)


def _render_page(page:dict,data:dict,index:int,total:int,families:list[str]):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    from publication_support.audit_panel_alignment import require_matplotlib_panel_alignment
    opts=data["options"];layout=opts["layout"];locale=opts["locale"];width=opts["width_mm"];colour,muted,alternate=PALETTES[opts["palette"]]
    rows=page["rows"];fields=page["fields"];table_wrap_width=page["table_wrap_width"];n=len(page.get("patterns",[])) or len(rows)
    # Full text wraps and grows row height rather than being deleted or reduced
    # below the glyph-size floor.
    row_mm=page["row_height_mm"]
    height_mm=40+n*row_mm
    if height_mm>170:raise ValueError("Page exceeds 170 mm height despite adaptive pagination")
    fig=plt.figure(figsize=(width/25.4,height_mm/25.4),facecolor="white")
    title=str(opts.get("title") or _label(layout,locale));width_chars=52 if width==183 else 29
    wrapped_title=_wrap(title,width_chars);title_lines=len(wrapped_title.splitlines())
    top=1-(17+max(0,title_lines-1)*3.4)/height_mm;bottom=19/height_mm
    if top-bottom<.2:raise ValueError("Title is too long for the page; shorten title or use a larger page")
    fig.text(.06,1-3/height_mm,wrapped_title,ha="left",va="top",fontsize=7,linespacing=1.2)
    subtitle=str(page["group"]["key"])+f" · {index}/{total}"
    fig.text(.06,1-(6.7+max(0,title_lines-1)*3.4)/height_mm,_wrap(subtitle,width_chars+8),ha="left",va="top",fontsize=6.5,color="#555555")
    left=.17 if width==183 else .27;right=.95
    panel_axes=[];panel_ids=[];exemptions=[];row_groups=None;columns=None
    if layout in ("forest_table","compact_forest","effect_risk"):
        if not fields:
            ax=fig.add_axes([left,bottom,right-left,top-bottom]);panel_axes=[ax];panel_ids=["a"]
        else:
            gap=.055 if width==183 else .055;forest_width=(right-left-gap)*(.59 if width==183 else .48)
            ax=fig.add_axes([left,bottom,forest_width,top-bottom]);table=fig.add_axes([left+forest_width+gap,bottom,right-left-forest_width-gap,top-bottom]);_row_table(table,rows,fields,locale,"#444444",table_wrap_width)
            panel_axes=[ax,table];panel_ids=["a","b"];row_groups=[{"id":"effect-and-row-table","panels":panel_ids}]
        _forest(ax,rows,locale,colour,_limits(page["group"]["rows"]),options=opts)
        summary=_summary_label(rows,locale) if opts["model"]=="conservative" else opts["model"]
        ax.annotate(summary,(.5,1),xycoords="axes fraction",xytext=(0,1),textcoords="offset points",
                    ha="center",va="bottom",fontsize=6.5,color="#555555")
    elif layout=="subgroup_support":
        gap=.055;plot_width=(right-left-gap)*(.59 if width==183 else .48) if fields else right-left
        ax=fig.add_axes([left,bottom,plot_width,top-bottom]);ax.set_ylim(n-.5,-.5)
        ax.set_yticks(range(n));ax.set_yticklabels([_wrap(str(r.get("pattern",""))+" / "+str(r.get("group","")),14) for r in rows],fontsize=6.5);ax.tick_params(axis="y",length=0,pad=4)
        mx=max([float(r[k]) for r in page["group"]["rows"] for k in ("carrier_n","noncarrier_n") if _finite(r.get(k))]+[1]);ax.set_xlim(0,mx*1.14)
        for i,row in enumerate(rows):
            if row["display_status"]=="saved":
                ax.barh(i-.16,row["carrier_n"],height=.26,color=colour,edgecolor="none");ax.barh(i+.16,row["noncarrier_n"],height=.26,color=muted,edgecolor="none")
            else:ax.text(.5,i,_label("missing",locale),transform=ax.get_yaxis_transform(),ha="center",fontsize=6.5,color="#777777")
        ax.spines[["left","top","right"]].set_visible(False);ax.xaxis.set_major_locator(MaxNLocator(nbins=3,integer=True));ax.tick_params(axis="x",labelsize=6.5,length=2);ax.set_xlabel(_label("count",locale),fontsize=6.5)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=colour,label=_wrap(_label("carrier_n",locale),12)),Patch(facecolor=muted,label=_wrap(_label("noncarrier_n",locale),12))],loc="lower center",bbox_to_anchor=(.5,1.025),ncol=2,fontsize=6.5,frameon=False,handlelength=1.1,handletextpad=.5,columnspacing=1.2,borderaxespad=0,labelcolor="#222222")
        panel_axes=[ax];panel_ids=["a"]
        if fields:
            table=fig.add_axes([left+plot_width+gap,bottom,right-left-plot_width-gap,top-bottom]);_row_table(table,rows,fields,locale,"#444444",table_wrap_width);panel_axes.append(table);panel_ids.append("b");row_groups=[{"id":"counts-and-row-table","panels":panel_ids}]
    elif layout=="joint_contrasts":
        pats=page["patterns"];models=page["group"]["models"];gap=.055;table_fraction=.28 if fields else 0
        usable=right-left-gap*(len(models)-1)-(gap if fields else 0);each=usable*(1-table_fraction)/len(models)
        xlim=_limits(page["group"]["rows"])
        for j,model in enumerate(models):
            rr=[next((r for r in rows if r["pattern"]==p and r["model"]==model),{"pattern":p,"display_status":"missing_or_not_estimable"}) for p in pats]
            ax=fig.add_axes([left+j*(each+gap),bottom,each,top-bottom]);_forest(ax,rr,locale,colour if model=="SIMPLE" else alternate,xlim,ylabel=j==0,options=opts);ax.set_xlabel(str(page["group"]["unit"]),fontsize=6.5);ax.text(.5,1.025,model,transform=ax.transAxes,ha="center",va="bottom",fontsize=6.5)
            panel_axes.append(ax);panel_ids.append(chr(97+j))
        if fields:
            # Model-dependent table entries carry their model, never a pooled
            # value. Pattern and group metadata may remain one aligned entry.
            table_rows=_aligned_table_rows(rows,pats,fields,"model")
            table_left=left+len(models)*(each+gap);table=fig.add_axes([table_left,bottom,right-table_left,top-bottom]);_row_table(table,table_rows,fields,locale,"#444444",table_wrap_width);panel_axes.append(table);panel_ids.append(chr(97+len(models)))
            # These are intentionally unequal widths: the effect panels are
            # comparable, whereas the ancillary table has a different role.
            exemptions=[{"panels":[panel_ids[-1]],"checks":["panel-width"],"reason":"Ancillary aligned text table; model effect panels remain equal width"}]
        row_groups=[{"id":"saved-model-contrasts","panels":panel_ids}]
    else:
        pats=page["patterns"];traits=page["traits"];lookup={(r["pattern"],r["trait"]):r for r in rows}
        import numpy as np
        values=np.array([[lookup.get((p,t),{}).get("column_standardized_mean",np.nan) for t in traits] for p in pats],dtype=float)
        plot_width=(right-left-.09)*(.59 if width==183 else .51) if fields else right-left-.09
        negative={"natural":"#a77e55","accessible":"#D55E00","gray":"#bcbcbc"}[opts["palette"]]
        ax=fig.add_axes([left,bottom,plot_width,top-bottom]);cmap=LinearSegmentedColormap.from_list("relative_response",[negative,"#faf9f5",colour]);cmap.set_bad("#dddddd")
        vmax=max([abs(float(r["column_standardized_mean"])) for r in data["rows"] if _finite(r.get("column_standardized_mean"))]+[1]);image=ax.imshow(np.ma.masked_invalid(values),aspect="auto",interpolation="nearest",cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set_yticks(range(len(pats)));ax.set_yticklabels([_wrap(p,page["label_wrap_width"]) for p in pats],fontsize=6.5);ax.set_xticks(range(len(traits)));ax.set_xticklabels([_wrap(t,12) for t in traits],fontsize=6.5);ax.tick_params(length=0,pad=4)
        ax.set_xlabel(_wrap(_label("standardized",locale),40 if width==183 else 25),fontsize=6.5,labelpad=4);ax.spines[:].set_visible(False)
        cax=fig.add_axes([left+plot_width+.02,bottom,.014,top-bottom]);cb=fig.colorbar(image,cax=cax);cb.ax.tick_params(labelsize=6.5,length=2);cb.set_ticks([-vmax,0,vmax]);cb.ax.yaxis.set_major_formatter(lambda v,pos:_format(v));cb.outline.set_visible(False)
        panel_axes=[ax];panel_ids=["a"]
        if fields:
            table_left=left+plot_width+.09;table=fig.add_axes([table_left,bottom,right-table_left,top-bottom]);table_rows=_aligned_table_rows(rows,pats,fields,"trait");_row_table(table,table_rows,fields,locale,"#444444",table_wrap_width);panel_axes.append(table);panel_ids.append("b");row_groups=[{"id":"responses-and-row-table","panels":panel_ids}]
    if len(panel_axes)>1:
        from matplotlib.transforms import offset_copy
        # Separate panel letters and the forest/table headings in physical points.
        letter_height = 11 if layout in ("forest_table","compact_forest","effect_risk") else 6
        for ax,letter in zip(panel_axes,panel_ids):ax.text(0,1,letter,transform=offset_copy(ax.transAxes,fig=fig,x=-6,y=letter_height,units="points"),ha="left",va="bottom",fontsize=8,fontweight="bold",fontfamily="DejaVu Sans")
    # Every multi-panel template explicitly measures the final equal y edges.
    alignment=require_matplotlib_panel_alignment(fig,axes=panel_axes,panel_ids=panel_ids,row_groups=row_groups,exemptions=exemptions,require_panel_labels=len(panel_axes)>1,tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    return fig,alignment,{"width_mm":width,"height_mm":height_mm,"plot_rows":n,"row_height_mm":row_mm,"title":title,"visible_fields":fields,"axis_scale":"saved standardized response" if layout=="response_heatmap" else "within trait original scale" if layout in ("forest_table","compact_forest","effect_risk") else page["group"].get("unit","material counts")}


def render_publication(result:dict,modules:dict|None,options:dict|None,outdir:str|Path,source_receipt:dict|None=None)->dict:
    """Render PNG/SVG/PDF pages with alignment and optional PDF geometry QA."""
    data=prepare_publication_data(result,modules,options);opts=data["options"];plans=_page_plan(data)
    if len(plans)>500:raise ValueError("Selection requires over 500 pages; split by explicit scientific groups")
    result_before=_sha(result);modules_before=_sha(modules or {})
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from publication_support.audit_pdf_text import audit_pdf as audit_text
    from pdf_geometry import audit_pdf as audit_collisions, exit_code as collision_exit
    texts=[str(opts.get("title","")),str(opts.get("note",""))]+[_label(k,opts["locale"]) for k in LABELS]+[str(r.get(k,"")) for r in data["rows"] for k in ("pattern","trait","group","unit",*opts["fields"])]
    families,font_receipt=_fonts(opts,texts)
    destination=Path(outdir).resolve()
    if destination.exists() and any(destination.iterdir()):raise ValueError("Publication output directory must be empty")
    destination.mkdir(parents=True,exist_ok=True)
    files=[];page_manifest=[]
    def record(path:Path,role:str,page:int|None=None,fmt:str|None=None):
        files.append({"name":path.name,"path":str(path.resolve()),"relative":path.relative_to(destination).as_posix(),"role":role,"page":page,"format":fmt or path.suffix.lstrip("."),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size})
    def save_json(name,value,role):
        path=destination/name;path.write_text(json.dumps(_plain(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8");record(path,role)
    settings={**opts,"renderer":"ORYVIA_PUBLICATION_V1","font":font_receipt};settings_hash=_sha(settings)
    save_json("settings.json",settings,"settings");save_json("selection_rules.json",data["selection_rules"],"selection")
    save_json("source_receipt.json",source_receipt or {},"source_receipt")
    save_json("source_rows.json",data["rows"],"source_data")
    keys=list(dict.fromkeys(k for row in data["rows"] for k in row))
    source_tsv=destination/"source.tsv"
    with source_tsv.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=keys,delimiter="\t",lineterminator="\n");writer.writeheader()
        for row in data["rows"]:writer.writerow({k:_json(v) if isinstance(v,(dict,list,tuple)) else ("" if v is None else v) for k,v in _plain(row).items()})
    record(source_tsv,"source_data")
    legend=destination/"legend.txt";legend.write_text(_legend(data,result),encoding="utf8");record(legend,"legend")
    source=destination/"publication_figures.so";shutil.copyfile(__file__,source);record(source,"native_renderer")
    support_dest=destination/"publication_support";support_dest.mkdir()
    for helper in (HERE/"publication_support").iterdir():
        if helper.is_file() and (helper.suffix in (".py",".json",".md",".txt") or helper.name.startswith("LICENSE")):
            copied=support_dest/helper.name;shutil.copyfile(helper,copied);record(copied,"qa_source")
    # Explicit families enable per-glyph fallback. A generic 'sans-serif'
    # family may choose only the first Latin font and leave Chinese as tofu.
    rc=publication_rc(families)
    with mpl.rc_context(rc):
        for number,page in enumerate(plans,1):
            prefix="page_"+str(number).zfill(3);fig=None
            try:
                with warnings.catch_warnings(record=True) as render_warnings:
                    warnings.simplefilter("always",UserWarning)
                    fig,alignment,geometry=_render_page(page,data,number,len(plans),families)
                    # Fixed physical dimensions are preserved; bbox_inches=tight
                    # would silently alter the declared 89/183 mm contract.
                    formats=export_figure(fig,destination,prefix,opts["dpi"],opts["include_tiff"])
                    for fmt in formats:record(destination/(prefix+"."+fmt),"figure",number,fmt)
                glyph_warnings=[str(w.message) for w in render_warnings if "Glyph" in str(w.message) and "missing" in str(w.message)]
                if glyph_warnings:raise ValueError("Actual rendered font lacks requested glyphs: "+glyph_warnings[0])
                save_json(prefix+".alignment.json",alignment,"alignment_audit")
                pdf=destination/(prefix+".pdf");text_report=audit_text(pdf.read_bytes(),minimum_pt=5.0)
                save_json(prefix+".text_audit.json",text_report,"text_audit")
                if not text_report.get("auditable") or text_report.get("below_minimum_count",0):raise ValueError("PDF text audit failed or was not auditable for "+prefix)
                try:
                    collision=audit_collisions(pdf)
                except (ImportError, RuntimeError) as error:
                    if not any(name in str(error).lower() for name in ('pymupdf','fitz')):
                        raise
                    collision={"verdict":"UNAVAILABLE","auditable":False,
                               "reason":"Optional PyMuPDF geometry auditor is not installed.",
                               "installation":"See THIRD_PARTY_NOTICES.md and requirements_pdf_audit.lock."}
                collision["pdf"]=pdf.name
                save_json(prefix+".collision_audit.json",collision,"collision_audit")
                if collision.get("verdict")!="UNAVAILABLE" and collision_exit(collision,strict=False):raise ValueError("Rendered PDF collision audit blocks "+prefix+": "+str(collision.get("verdict")))
                page_manifest.append({"page":number,"files":{fmt:prefix+"."+fmt for fmt in formats},"source_row_keys":[r["source_row_key"] for r in page["rows"]],"source_row_indices":[r["source_row_index"] for r in page["rows"]],"selected_records":len(page["rows"]),"missing_records":sum(r["display_status"]!="saved" for r in page["rows"]),"group":page["group"]["key"],"range_start":page["range_start"],"range_end":page["range_end"],"geometry":geometry,"alignment_verdict":alignment.get("verdict"),"pdf_glyph_floor_pt":text_report.get("minimum_found_pt"),"collision_verdict":collision.get("verdict"),"collision_warnings_review":[]})
            finally:
                if fig is not None:plt.close(fig)
    actual_keys={k for p in page_manifest for k in p["source_row_keys"]};requested_keys={r["source_row_key"] for r in data["rows"]}
    if actual_keys!=requested_keys:raise ValueError("Figure pagination failed full selected-row coverage")
    receipt={"schema":"ORYVIA_PUBLICATION_RECEIPT_V1","backend":"Python / Matplotlib","source":source_receipt or {},"source_table":data["source_table"],"source_result_sha256":result_before,"source_modules_sha256":modules_before,"source_rows_sha256":data["source_rows_sha256"],"settings_sha256":settings_hash,"source_unchanged":result_before==_sha(result) and modules_before==_sha(modules or {}),"selected_record_count":len(data["rows"]),"rendered_unique_record_count":len(actual_keys),"full_selection_coverage":actual_keys==requested_keys,"page_count":len(page_manifest),"fit_performed":False,"new_posterior_created":False,"font":font_receipt,"qa":{"panel_alignment":"measured after final draw; 1.5 pt tolerance","pdf_text":"minimum rendered glyph 5 pt","collisions":"Optional same-PDF geometry audit; detected failures block export; missing dependency is UNAVAILABLE","visual_review":"rendered PDFs require final physical-size human inspection; automated checks do not prove journal acceptance"}}
    manifest={"schema":"ORYVIA_PUBLICATION_MANIFEST_V1","layout":opts["layout"],"options":opts,"selection_rules":data["selection_rules"],"pages":page_manifest,"settings_sha256":settings_hash,"source_rows_sha256":data["source_rows_sha256"],"scientific_contract":{"question":"Which saved candidates have favourable effect, uncertainty and observable material support?","archetype":"quantitative grid","primary_evidence":"saved adjusted effect and uncertainty","subordinate_evidence":"observed support and dependent sensitivity summaries","no_independent_votes":True,"reuse_level":"build anew; skill helpers are unmodified QA infrastructure"}}
    receipt["style_version"]=STYLE_VERSION
    receipt["figure_guidance"]=FIGURE_GUIDANCE
    receipt["export_contract"]={"width_mm":opts["width_mm"],"raster_dpi":opts["dpi"],"formats":formats,"tiff_compression":"LZW" if opts["include_tiff"] else None,"editable_svg_text":True,"pdf_fonttype":42}
    save_json("receipt.json",receipt,"receipt");save_json("manifest.json",manifest,"manifest")
    return {"files":files,"manifest":manifest,"receipt":receipt}
