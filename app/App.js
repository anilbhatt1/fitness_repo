import { useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator, Modal, Pressable, ScrollView, StyleSheet, Text, TextInput, View,
} from 'react-native';
import Slider from '@react-native-community/slider';
import { StatusBar } from 'expo-status-bar';
import { LinearGradient } from 'expo-linear-gradient';
import Animated, { FadeIn, FadeInDown } from 'react-native-reanimated';
import {
  useFonts, SpaceGrotesk_500Medium, SpaceGrotesk_600SemiBold, SpaceGrotesk_700Bold,
} from '@expo-google-fonts/space-grotesk';

// Backend base URL. EXPO_PUBLIC_API_URL overrides if set. Otherwise: when the web build is served
// from its own (non-localhost) origin — i.e. deployed on Cloud Run — call the API same-origin with
// relative paths (''); in local web dev / native, fall back to the local API on :8000.
function defaultApiBase() {
  if (typeof window !== 'undefined' && window.location) {
    const host = window.location.hostname;
    if (host !== 'localhost' && host !== '127.0.0.1') return ''; // deployed: same origin
  }
  return 'http://localhost:8000';
}
const API = process.env.EXPO_PUBLIC_API_URL || defaultApiBase();

const KCAL_PER_KG = 7700;
const kg = (n) => Number(n).toFixed(1) + ' kg';
const kcal = (n) => Math.round(Number(n)).toLocaleString('en-US') + ' kcal';
const pct = (n) => (n * 100).toFixed(0) + '%';
const fmtDate = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', year: 'numeric' });
const clamp01 = (x) => Math.max(0, Math.min(1, x));

// Each fix fully closes the gap (so shortfall 0 kg / ~50% odds is the same for all three) — what
// differs is the *trade-off*. Surface that mechanism instead of the identical result line.
function fixDetail(v, targetDateIso) {
  if (v.lever === 'eat_less') {
    return `cut ${kcal(v.extra_deficit)}/day from food — closes the gap by your date`;
  }
  if (v.lever === 'move_more') {
    return `burn ${kcal(v.extra_deficit)}/day extra — same result, more food freedom`;
  }
  if (v.lever === 'extend_date') {
    let when = '';
    if (targetDateIso && v.extra_days != null) {
      const d = new Date(targetDateIso);
      d.setDate(d.getDate() + v.extra_days);
      when = d.toLocaleDateString('en-US', { month: 'short', year: 'numeric' });
    }
    return `keep your pace — reach it ${when ? `by ${when}` : `${v.extra_days} days later`}`;
  }
  return `shortfall ${kg(v.shortfall_kg)} · ${Math.round(v.prob_success * 100)}% chance`;
}

// Plug the engine's real figures into the formula so the receipts show *how* the number arrived.
// Reads the EngineResult's value_json (the same numbers the critic grounds); no math added here.
function workedExample(er) {
  const v = er?.value_json || {};
  const pc = (x) => Math.round(x * 100) + '%';
  if (er?.kind === 'shortfall') {
    return `loss = ${v.daily_deficit} kcal/day × ${v.days_left} days ÷ ${KCAL_PER_KG} kcal/kg\n`
      + `projected = ${kg(v.current_weight)} − that loss = ${kg(v.projected_weight)}\n`
      + `shortfall = max(0, ${kg(v.projected_weight)} − ${kg(v.target_weight)}) = ${kg(v.shortfall_kg)}`;
  }
  if (er?.kind === 'montecarlo') {
    return `${Number(v.runs).toLocaleString()} seeded runs, each drawing a sustained daily deficit from\n`
      + `Normal(mean ${kcal(v.daily_deficit_mean)}, sd ${kcal(v.daily_deficit_stdev)}) over ${v.days_left} days\n`
      + `→ P(reach goal weight) = ${pc(v.prob_success)} · p10 ${kg(v.p10)} · p50 ${kg(v.p50)} · p90 ${kg(v.p90)}`;
  }
  if (er?.kind === 'fix_option') {
    return `apply this lever to the base scenario, then recompute\n`
      + `→ shortfall ${kg(v.shortfall_kg)} · ${pc(v.prob_success)} chance of the goal weight`;
  }
  return null;
}

// Vibrant dark palette (Gen-Z, screenshot-ready).
const C = {
  bg: '#0d1026', card: '#181c3d', cardEdge: '#2a2f5c',
  violet: '#8b5cf6', violetDeep: '#6d28d9', cyan: '#22d3ee',
  green: '#34d399', amber: '#fbbf24', rose: '#fb7185',
  textHi: '#f5f6ff', textMid: '#b8bee0', textLo: '#7e85b3',
};
const oddsColor = (p) => (p >= 0.8 ? C.green : p >= 0.5 ? C.amber : C.rose);

// Space Grotesk display font (geometric, techy — reads Gen-Z). Used on headings + numbers; body
// text keeps the system font for legibility.
const F = { bold: 'SpaceGrotesk_700Bold', semi: 'SpaceGrotesk_600SemiBold', med: 'SpaceGrotesk_500Medium' };
const AnimatedPressable = Animated.createAnimatedComponent(Pressable);
const GRAD_WARN = ['#7c3aed', '#c026d3'];   // violet → fuchsia (off-track hero)
const GRAD_GOOD = ['#0d9488', '#10b981'];   // teal → green (on-track hero)
const GRAD_BTN = ['#8b5cf6', '#6d28d9'];    // primary CTA

// Primary call-to-action with a gradient fill.
function GradientBtn({ label, onPress, disabled, colors = GRAD_BTN }) {
  return (
    <Pressable onPress={onPress} disabled={disabled}>
      <LinearGradient colors={colors} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={styles.btn}>
        <Text style={styles.btnText}>{label}</Text>
      </LinearGradient>
    </Pressable>
  );
}

export default function App() {
  const [screen, setScreen] = useState('dashboard'); // 'dashboard' | 'profile' | 'data'
  const [extra, setExtra] = useState(0);             // committed "eat less / move more" lever (drives the API)
  const [liveExtra, setLiveExtra] = useState(null);  // value while dragging (label + local estimate)
  const [data, setData] = useState(null);            // /goal/recalc response
  const [error, setError] = useState(null);
  const [receipts, setReceipts] = useState(null);    // /provenance response
  const [receiptsTitle, setReceiptsTitle] = useState('');
  const reqId = useRef(0);

  // AI Today Card (LangGraph pipeline + critic + HIL — steps 5-7)
  const [aiCard, setAiCard] = useState(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState(null);
  const [simLowConf, setSimLowConf] = useState(false);
  const [fontsLoaded] = useFonts({ SpaceGrotesk_500Medium, SpaceGrotesk_600SemiBold, SpaceGrotesk_700Bold });

  async function recalc(extraDeficit) {
    const id = ++reqId.current;
    try {
      const res = await fetch(`${API}/goal/recalc`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ extra_deficit: extraDeficit, delta_days: 0 }),
      });
      const body = await res.json();
      if (id === reqId.current) { setData(body); setError(null); } // latest wins
    } catch (e) {
      setError(`Can't reach the API at ${API}. Is the backend running?`);
    }
  }

  async function openReceipts(engineResultId, title) {
    setReceiptsTitle(title);
    setReceipts({ loading: true });
    try {
      const res = await fetch(`${API}/provenance/${engineResultId}`);
      setReceipts(await res.json());
    } catch (e) {
      setReceipts({ error: true });
    }
  }

  async function generateCard() {
    setAiError(null); setAiLoading(true); setAiCard(null);
    try {
      const body = simLowConf ? { confidence_override: 0.5 } : {};
      const res = await fetch(`${API}/card/today`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const d = await res.json();
      if (d.pending_hil) {           // pull the task payload so we can show what's under review
        try {
          const tasks = await (await fetch(`${API}/hil`)).json();
          d.review = tasks.find((t) => t.id === d.hil_task_id) || null;
        } catch (e) { /* non-fatal */ }
      }
      setAiCard(d);
    } catch (e) {
      setAiError(`Card generation failed at ${API}. Is the backend running?`);
    } finally {
      setAiLoading(false);
    }
  }

  async function resolveHil(decision) {
    setAiLoading(true);
    try {
      const res = await fetch(`${API}/hil/${aiCard.hil_task_id}/resolve`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision }),
      });
      const r = await res.json();
      setAiCard({ ...aiCard, pending_hil: false, review: null, resolved: true,
                  decision, card: r.card, critic_passed: r.critic_passed });
    } catch (e) {
      setAiError('Resolve failed.');
    } finally {
      setAiLoading(false);
    }
  }

  useEffect(() => { recalc(0); }, []);

  const sf = data?.shortfall.value_json;
  const mc = data?.montecarlo.value_json;

  // While dragging, show a cheap local estimate (no API call per tick); the authoritative numbers —
  // and the Monte Carlo bands / fixes, which we can't cheaply estimate — arrive on slide release.
  const dragging = liveExtra !== null;
  const shownExtra = dragging ? liveExtra : extra;
  const baseDeficit = sf ? sf.daily_deficit - extra : 0;        // daily deficit with no lever applied
  const estDeficit = baseDeficit + shownExtra;
  const estProjected = sf ? sf.current_weight - estDeficit * sf.days_left / KCAL_PER_KG : 0;
  const estShortfall = sf ? Math.max(0, estProjected - sf.target_weight) : 0;
  const dispShortfall = sf ? (dragging ? estShortfall : sf.shortfall_kg) : 0;
  const dispProjected = sf ? (dragging ? estProjected : sf.projected_weight) : 0;
  const dispDeficit = sf ? (dragging ? estDeficit : sf.daily_deficit) : 0;
  const onTrack = sf ? dispShortfall <= 0.05 : false;
  // Fraction of the weight-to-lose already projected to be covered.
  const lossProgress = sf ? clamp01((sf.current_weight - dispProjected) / (sf.current_weight - sf.target_weight)) : 0;

  if (!fontsLoaded) {
    return <View style={styles.screen}><Center><ActivityIndicator size="large" color={C.violet} /></Center></View>;
  }

  const dashboard = error ? (
    <Center><Text style={styles.err}>{error}</Text></Center>
  ) : !data ? (
    <Center><ActivityIndicator size="large" color={C.violet} /></Center>
  ) : (
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.eyebrow}>✦ FITNESS BUDDY</Text>
        <Text style={styles.h1}>{data.goal.label}</Text>
        <Text style={styles.sub}>
          {kg(data.goal.current_weight)} now · goal {kg(data.goal.target_weight)} by {fmtDate(data.goal.target_date)}
        </Text>
        <Text style={styles.sourceLine}>
          Current weight source:{' '}
          {data.shortfall.value_json.current_weight_source?.source === 'weight_log'
            ? `daily check-in on ${data.shortfall.value_json.current_weight_source.date}`
            : 'goal setup'}
        </Text>

        {/* Progress toward goal weight */}
        <View style={styles.progressWrap}>
          <View style={[styles.progressFill, { width: `${lossProgress * 100}%` }]} />
        </View>
        <Text style={styles.progressLbl}>
          On pace to reach {kg(dispProjected)} of your {kg(data.goal.target_weight)} goal ({pct(lossProgress)} there)
        </Text>

        {/* Momentum Today Card — the hero */}
        <Animated.View entering={FadeIn.duration(550)}>
          <LinearGradient colors={onTrack ? GRAD_GOOD : GRAD_WARN}
                          start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={styles.momentumCard}>
            <Text style={styles.momKicker}>✦  TODAY'S MOMENTUM  ✦</Text>
            {onTrack ? (
              <Text style={styles.momText}>
                You're on track to hit your goal — {data.goal.label.toLowerCase()}. Hold this pace and
                you'll get there with room to spare. ✨
              </Text>
            ) : (
              <Text style={styles.momText}>
                At your current pace you'll finish{' '}
                <Text style={styles.momLink} onPress={() => openReceipts(data.shortfall.id, 'Shortfall')}>
                  {kg(dispShortfall)} short
                </Text>{' '}
                of your goal by {fmtDate(data.goal.target_date)} — but the future isn't fixed. Tap the
                number for the receipts.
              </Text>
            )}
            <Text style={styles.momNote}>
              Every figure is computed by the engine and traceable to a meal or workout — tap to verify.
            </Text>
          </LinearGradient>
        </Animated.View>

        {/* Draggable deficit lever — "tune your future" */}
        <Animated.View style={styles.card} entering={FadeInDown.duration(450).delay(80)}>
          <View style={styles.rowBetween}>
            <Text style={styles.cardTitle}>Tune your future</Text>
            <Text style={styles.leverPill}>+{kcal(shownExtra)}/day</Text>
          </View>
          <Text style={styles.sub}>Drag to eat a little less or move a little more, and watch the projection shift.</Text>
          <Slider
            style={{ width: '100%', height: 44, marginTop: 6 }}
            minimumValue={0} maximumValue={600} step={5}
            value={shownExtra}
            minimumTrackTintColor={C.violet} maximumTrackTintColor={C.cardEdge}
            thumbTintColor={C.cyan}
            onValueChange={(v) => setLiveExtra(v)}
            onSlidingComplete={(v) => { setLiveExtra(null); setExtra(v); recalc(v); }}
          />
          <View style={styles.statsRow}>
            <Stat label="Daily deficit" value={kcal(dispDeficit)} />
            <Stat label="Days left" value={String(sf.days_left)} />
            <Stat label="Shortfall" value={kg(dispShortfall)}
                  color={onTrack ? C.green : C.rose} />
          </View>
          {dragging && <Text style={styles.estimating}>estimating live — release to confirm</Text>}
        </Animated.View>

        {/* Monte Carlo odds */}
        <Animated.View style={styles.card} entering={FadeInDown.duration(450).delay(160)}>
          <Text style={styles.cardTitle}>Odds of hitting your goal weight</Text>
          <View style={styles.rowBetween}>
            <Text style={[styles.big, { color: oddsColor(mc.prob_success) }]}>{pct(mc.prob_success)}</Text>
            <Text style={styles.oddsHint}>{mc.runs.toLocaleString()} simulations</Text>
          </View>
          <View style={styles.probTrack}>
            <View style={[styles.probFill,
              { width: `${mc.prob_success * 100}%`, backgroundColor: oddsColor(mc.prob_success) }]} />
          </View>
          <Text style={styles.sub}>
            Likely landing {kg(mc.p10)} – {kg(mc.p90)} · median {kg(mc.p50)}
          </Text>
        </Animated.View>

        {/* The 3 ranked fixes — instant engine math (Layer B); the AI card adds the LLM advisor's pick */}
        <Text style={styles.h2}>3 ways to bend the curve</Text>
        <Text style={styles.sectionSub}>Instant engine math — each lever fully closes the gap. The AI card below adds the advisor's ranked pick.</Text>
        {data.fixes.map((f, i) => (
          <AnimatedPressable key={f.id} style={styles.fix} entering={FadeInDown.duration(400).delay(220 + i * 70)}
                             onPress={() => openReceipts(f.id, f.value_json.label)}>
            <View style={styles.rankBadge}><Text style={styles.rankText}>{i + 1}</Text></View>
            <View style={{ flex: 1 }}>
              <Text style={styles.fixLabel}>{f.value_json.label}</Text>
              <Text style={styles.fixMeta}>{fixDetail(f.value_json, data.goal.target_date)}</Text>
            </View>
            <View style={styles.fixRight}>
              <Text style={[styles.fixOdds, { color: oddsColor(f.value_json.prob_success) }]}>
                {pct(f.value_json.prob_success)}
              </Text>
              <Text style={styles.fixOddsLbl}>odds after</Text>
            </View>
          </AnimatedPressable>
        ))}
        <Text style={styles.footer}>Tap any fix or the shortfall to open its receipts.</Text>

        {/* AI Today Card — LangGraph pipeline + critic + HIL (steps 5-7) */}
        <Text style={styles.h2}>AI Today Card</Text>
        <View style={styles.card}>
          <Text style={styles.sub}>
            Written by the LangGraph pipeline (synthesize → critic → publish). The model writes the
            text; the critic verifies every number and its tone; low-confidence runs pause for a human.
          </Text>

          <Pressable style={styles.simRow} onPress={() => setSimLowConf((v) => !v)}>
            <View style={[styles.checkbox, simLowConf && styles.checkboxOn]}>
              {simLowConf && <Text style={styles.checkMark}>✓</Text>}
            </View>
            <Text style={styles.simLabel}>Simulate low-confidence data (route to human review)</Text>
          </Pressable>

          <GradientBtn label={aiLoading ? 'Running…' : "Generate today's card"}
                       onPress={generateCard} disabled={aiLoading} />

          {aiError && <Text style={styles.err}>{aiError}</Text>}

          {aiCard?.pending_hil && (
            <View style={styles.hilBox}>
              <Text style={styles.hilTitle}>⏳ Held for human review</Text>
              <Text style={styles.hilMeta}>
                trigger: {aiCard.hil_trigger}
                {aiCard.review ? ` · data confidence ${aiCard.review.payload.data_confidence}` : ''}
              </Text>
              {aiCard.review?.payload?.draft_card && (
                <Text style={styles.hilDraft}>Draft under review: “{aiCard.review.payload.draft_card}”</Text>
              )}
              <AdviceList actions={aiCard.review?.payload?.actions} onOpen={openReceipts}
                          head="ADVISOR'S RANKED MOVES (PENDING REVIEW)" />
              <View style={styles.hilBtns}>
                <Pressable style={[styles.btn, styles.btnApprove]} onPress={() => resolveHil('approve')} disabled={aiLoading}>
                  <Text style={styles.btnText}>Approve & publish</Text>
                </Pressable>
                <Pressable style={[styles.btn, styles.btnReject]} onPress={() => resolveHil('reject')} disabled={aiLoading}>
                  <Text style={styles.btnText}>Reject</Text>
                </Pressable>
              </View>
            </View>
          )}

          {aiCard && !aiCard.pending_hil && aiCard.card && (
            <View style={styles.aiResult}>
              <Text style={styles.aiCardText}>{aiCard.card.text}</Text>
              <AdviceList actions={aiCard.card.actions} onOpen={openReceipts}
                          head="YOUR MOVE, RANKED BY THE ADVISOR" />
              <Text style={styles.badge}>
                ✓ verified by critic{aiCard.card.human_reviewed ? ' · human-approved' : ''}
                {typeof aiCard.retries === 'number' ? ` · ${aiCard.retries} retries` : ''}
              </Text>
            </View>
          )}

          {aiCard && !aiCard.pending_hil && !aiCard.card && (
            <Text style={styles.err}>
              Card blocked (not published): {aiCard.decision === 'reject' ? 'rejected by reviewer' : 'failed verification'}.
            </Text>
          )}
        </View>
      </ScrollView>
  );

  return (
    <View style={styles.screen}>
      <StatusBar style="light" />
      <View style={styles.nav}>
        <Pressable style={[styles.navTab, screen === 'dashboard' && styles.navTabActive]}
                   onPress={() => setScreen('dashboard')}>
          <Text style={[styles.navTabText, screen === 'dashboard' && styles.navTabTextActive]}>Dashboard</Text>
        </Pressable>
        <Pressable style={[styles.navTab, screen === 'profile' && styles.navTabActive]}
                   onPress={() => setScreen('profile')}>
          <Text style={[styles.navTabText, screen === 'profile' && styles.navTabTextActive]}>Profile</Text>
        </Pressable>
        <Pressable style={[styles.navTab, screen === 'data' && styles.navTabActive]}
                   onPress={() => setScreen('data')}>
          <Text style={[styles.navTabText, screen === 'data' && styles.navTabTextActive]}>Data</Text>
        </Pressable>
      </View>

      {screen === 'dashboard'
        ? dashboard
        : screen === 'profile'
          ? <ProfileScreen API={API} onChanged={() => recalc(extra)} />
          : <DataScreen API={API} onChanged={() => recalc(extra)} />}

      <ReceiptsModal title={receiptsTitle} receipts={receipts} onClose={() => setReceipts(null)} />
    </View>
  );
}

function ReceiptsModal({ title, receipts, onClose }) {
  return (
    <Modal visible={!!receipts} animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.modalWrap}>
        <View style={styles.modal}>
          <View style={styles.modalHead}>
            <Text style={styles.h2}>Receipts · {title}</Text>
            <Pressable onPress={onClose}><Text style={styles.close}>✕</Text></Pressable>
          </View>
          {receipts?.loading && <ActivityIndicator color={C.violet} />}
          {receipts?.error && <Text style={styles.err}>Couldn't load provenance.</Text>}
          {receipts?.engine_result && (
            <ScrollView>
              <Text style={styles.formula}>{receipts.engine_result.formula}</Text>
              {workedExample(receipts.engine_result) && (
                <Text style={styles.worked}>{workedExample(receipts.engine_result)}</Text>
              )}
              <Text style={styles.sub}>
                engine v{receipts.engine_result.engine_version}
                {receipts.engine_result.seed != null ? ` · seed ${receipts.engine_result.seed}` : ''}
                {' · '}{receipts.sources.length} log entries (latest first)
              </Text>
              {[...receipts.sources]
                .sort((a, b) => (a.transaction.date < b.transaction.date ? 1 : -1))  // latest on top
                .map((s, i) => (
                <View key={i} style={styles.txn}>
                  <Text style={styles.txnMain}>
                    {s.transaction.date} · {s.transaction.category} · {kcal(s.transaction.amount)}
                  </Text>
                  <Text style={styles.txnSub}>
                    {s.transaction.description} · {s.transaction.account.name} · source:{' '}
                    {s.provenance.source_type} (conf {s.provenance.confidence})
                  </Text>
                </View>
              ))}
            </ScrollView>
          )}
        </View>
      </View>
    </Modal>
  );
}

const SAMPLE_CSV = `date,amount,category,account,description
2026-06-15,1200,meal,Activity Log,Light eating day
2026-06-15,700,workout,Activity Log,Long run
2026-06-16,650,workout,Activity Log,Spin class`;

// §6.2 — demo-admin data screen: CSV import (versioned, provenance-tagged) + reset to hero.
function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

function ProfileScreen({ API, onChanged }) {
  const [form, setForm] = useState(null);
  const [weightDate, setWeightDate] = useState(todayIso());
  const [weightKg, setWeightKg] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [result, setResult] = useState(null);

  function update(key, value) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  async function load() {
    setErr(null);
    try {
      const res = await fetch(`${API}/profile-goal`);
      const d = await res.json();
      setForm({
        sex: d.profile.sex,
        age: String(d.profile.age),
        height_cm: String(d.profile.height_cm),
        activity_level: d.profile.activity_level,
        label: d.goal.label,
        target_weight: String(d.goal.target_weight),
        target_date: d.goal.target_date,
        current_weight: String(d.goal.current_weight),
      });
      setWeightKg(String(d.goal.current_weight));
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    }
  }

  async function saveProfileGoal() {
    setBusy(true); setErr(null); setResult(null);
    try {
      const res = await fetch(`${API}/profile-goal`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...form,
          age: Number(form.age),
          height_cm: Number(form.height_cm),
          target_weight: Number(form.target_weight),
          current_weight: Number(form.current_weight),
        }),
      });
      const d = await res.json();
      if (!res.ok) setErr(d.detail || 'Save failed.');
      else {
        setResult('Profile and goal saved. Dashboard projection refreshed.');
        onChanged && onChanged();
        load();
      }
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  async function saveWeight() {
    setBusy(true); setErr(null); setResult(null);
    try {
      const res = await fetch(`${API}/weight`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ date: weightDate, weight_kg: Number(weightKg) }),
      });
      const d = await res.json();
      if (!res.ok) setErr(d.detail || 'Weight check-in failed.');
      else {
        setResult(`Saved ${kg(d.weight.weight_kg)} for ${d.weight.date}. Dashboard projection refreshed.`);
        update('current_weight', String(d.weight.weight_kg));
        onChanged && onChanged();
      }
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  useEffect(() => { load(); }, []);

  if (!form) {
    return <Center>{err ? <Text style={styles.err}>{err}</Text> : <ActivityIndicator color={C.violet} />}</Center>;
  }

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.eyebrow}>SETUP</Text>
      <Text style={styles.h1}>Profile</Text>
      <Text style={styles.sub}>
        These values feed the engine. The LLM can explain the result, but it does not choose these numbers.
      </Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Body and activity</Text>
        <View style={styles.segmentRow}>
          {['female', 'male'].map((s) => (
            <Pressable key={s} style={[styles.segment, form.sex === s && styles.segmentOn]}
                       onPress={() => update('sex', s)}>
              <Text style={[styles.segmentText, form.sex === s && styles.segmentTextOn]}>{s}</Text>
            </Pressable>
          ))}
        </View>
        <Field label="Age" value={form.age} onChangeText={(v) => update('age', v)} keyboardType="numeric" />
        <Field label="Height (cm)" value={form.height_cm} onChangeText={(v) => update('height_cm', v)} keyboardType="numeric" />
        <Text style={styles.fieldLabel}>Activity level</Text>
        <View style={styles.segmentWrap}>
          {['sedentary', 'light', 'moderate', 'very', 'extra'].map((a) => (
            <Pressable key={a} style={[styles.segmentSmall, form.activity_level === a && styles.segmentOn]}
                       onPress={() => update('activity_level', a)}>
              <Text style={[styles.segmentText, form.activity_level === a && styles.segmentTextOn]}>{a}</Text>
            </Pressable>
          ))}
        </View>
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Goal</Text>
        <Field label="Goal label" value={form.label} onChangeText={(v) => update('label', v)} />
        <Field label="Current weight (kg)" value={form.current_weight}
               onChangeText={(v) => update('current_weight', v)} keyboardType="numeric" />
        <Field label="Target weight (kg)" value={form.target_weight}
               onChangeText={(v) => update('target_weight', v)} keyboardType="numeric" />
        <Field label="Target date (YYYY-MM-DD)" value={form.target_date}
               onChangeText={(v) => update('target_date', v)} autoCapitalize="none" />
        <GradientBtn label={busy ? 'Saving...' : 'Save profile and goal'}
                     onPress={saveProfileGoal} disabled={busy} />
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Daily weight check-in</Text>
        <Text style={styles.sub}>
          This creates a weight log. The latest check-in becomes the current weight used by the projection.
        </Text>
        <Field label="Date (YYYY-MM-DD)" value={weightDate} onChangeText={setWeightDate} autoCapitalize="none" />
        <Field label="Weight (kg)" value={weightKg} onChangeText={setWeightKg} keyboardType="numeric" />
        <GradientBtn label={busy ? 'Saving...' : 'Save daily weight'} onPress={saveWeight} disabled={busy} />
      </View>

      {err && <Text style={styles.err}>{err}</Text>}
      {result && <Text style={styles.okMsg}>{result}</Text>}
    </ScrollView>
  );
}

function Field({ label, ...props }) {
  return (
    <View style={styles.field}>
      <Text style={styles.fieldLabel}>{label}</Text>
      <TextInput {...props} style={styles.fieldInput} placeholderTextColor={C.textLo} />
    </View>
  );
}

function DataScreen({ API, onChanged }) {
  const [csv, setCsv] = useState(SAMPLE_CSV);
  const [lowConf, setLowConf] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [err, setErr] = useState(null);
  const [rows, setRows] = useState([]);
  const [accounts, setAccounts] = useState([]);
  const [filter, setFilter] = useState({ category: 'all', account: 'all', q: '' });
  const [editing, setEditing] = useState(null);

  async function loadRows(nextFilter = filter) {
    try {
      const params = new URLSearchParams();
      if (nextFilter.category !== 'all') params.set('category', nextFilter.category);
      if (nextFilter.account !== 'all') params.set('account', nextFilter.account);
      if (nextFilter.q.trim()) params.set('q', nextFilter.q.trim());
      const suffix = params.toString() ? `?${params.toString()}` : '';
      const d = await (await fetch(`${API}/activity${suffix}`)).json();
      setRows(d.activities || []);
      setAccounts(d.accounts || []);
    } catch (e) {
      setErr(`Can't load activity rows from ${API}. Is the backend running?`);
    }
  }

  function applyFilter(next) {
    const merged = { ...filter, ...next };
    setFilter(merged);
    loadRows(merged);
  }

  async function doImport() {
    setBusy(true); setErr(null); setResult(null);
    try {
      const res = await fetch(`${API}/import/csv`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_text: csv, confidence: lowConf ? 0.5 : 0.95 }),
      });
      const d = await res.json();
      if (!res.ok) setErr(d.detail || 'Import failed.');
      else { setResult(d); await loadRows(); onChanged && onChanged(); }
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  async function doReset() {
    setBusy(true); setErr(null); setResult(null);
    try {
      const d = await (await fetch(`${API}/admin/reset`, { method: 'POST' })).json();
      setResult({ reset: true, ...d });
      await loadRows();
      onChanged && onChanged();
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  async function saveEdit() {
    setBusy(true); setErr(null); setResult(null);
    try {
      const res = await fetch(`${API}/activity/${editing.id}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          date: editing.date,
          amount: Number(editing.amount),
          category: editing.category,
          account: editing.account.name,
          description: editing.description,
        }),
      });
      const d = await res.json();
      if (!res.ok) setErr(d.detail || 'Save failed.');
      else {
        setEditing(null);
        setResult({ edited: true });
        await loadRows();
        onChanged && onChanged();
      }
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  async function deleteRow(id) {
    setBusy(true); setErr(null); setResult(null);
    try {
      const res = await fetch(`${API}/activity/${id}`, { method: 'DELETE' });
      const d = await res.json();
      if (!res.ok) setErr(d.detail || 'Delete failed.');
      else {
        setResult({ deleted: true });
        await loadRows();
        onChanged && onChanged();
      }
    } catch (e) {
      setErr(`Can't reach the API at ${API}. Is the backend running?`);
    } finally { setBusy(false); }
  }

  useEffect(() => { loadRows(); }, []);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.eyebrow}>DATA MANAGEMENT</Text>
      <Text style={styles.h1}>Activity log</Text>
      <Text style={styles.sub}>Import meals and workouts, review existing rows, and correct entries without losing history.</Text>

      <View style={styles.card}>
        <View style={styles.rowBetween}>
          <Text style={styles.cardTitle}>Existing data</Text>
          <Text style={styles.oddsHint}>{rows.length} rows</Text>
        </View>
        <View style={styles.segmentRow}>
          {['all', 'meal', 'workout'].map((c) => (
            <Pressable key={c} style={[styles.segment, filter.category === c && styles.segmentOn]}
                       onPress={() => applyFilter({ category: c })}>
              <Text style={[styles.segmentText, filter.category === c && styles.segmentTextOn]}>{c}</Text>
            </Pressable>
          ))}
        </View>
        <Field label="Search description" value={filter.q}
               onChangeText={(v) => applyFilter({ q: v })} autoCapitalize="none" />
        <Text style={styles.fieldLabel}>Source</Text>
        <View style={styles.segmentWrap}>
          {['all', ...accounts].map((a) => (
            <Pressable key={a} style={[styles.segmentSmall, filter.account === a && styles.segmentOn]}
                       onPress={() => applyFilter({ account: a })}>
              <Text style={[styles.segmentText, filter.account === a && styles.segmentTextOn]}>{a}</Text>
            </Pressable>
          ))}
        </View>
        {rows.slice(0, 20).map((r) => (
          <View key={r.id} style={styles.dataRow}>
            <View style={{ flex: 1 }}>
              <Text style={styles.txnMain}>{r.date} · {r.category} · {kcal(r.amount)}</Text>
              <Text style={styles.txnSub}>{r.description} · {r.account.name} · {r.provenance.source_type}</Text>
            </View>
            <Pressable style={styles.rowAction} onPress={() => setEditing(r)}>
              <Text style={styles.rowActionText}>Edit</Text>
            </Pressable>
            <Pressable style={[styles.rowAction, styles.rowActionDanger]} onPress={() => deleteRow(r.id)} disabled={busy}>
              <Text style={styles.rowActionText}>Delete</Text>
            </Pressable>
          </View>
        ))}
        {rows.length === 0 && <Text style={styles.note}>No rows match this filter.</Text>}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Import CSV</Text>
        <Text style={styles.sub}>
          Schema: date, amount (kcal), category (meal/workout), account[, description]. Appended as a
          new versioned batch with its own provenance — nothing is overwritten. The engine recomputes
          on the next card.
        </Text>
        <TextInput multiline value={csv} onChangeText={setCsv} style={styles.csvInput}
                   placeholderTextColor={C.textLo} autoCapitalize="none" autoCorrect={false} />
        <Pressable style={styles.simRow} onPress={() => setLowConf((v) => !v)}>
          <View style={[styles.checkbox, lowConf && styles.checkboxOn]}>
            {lowConf && <Text style={styles.checkMark}>✓</Text>}
          </View>
          <Text style={styles.simLabel}>Low-confidence batch (conf 0.5 → next card routes to human review)</Text>
        </Pressable>
        <GradientBtn label={busy ? 'Working…' : 'Import CSV'} onPress={doImport} disabled={busy} />
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Reset sample data</Text>
        <Text style={styles.sub}>Restore the article's sample profile, goal, meals, workouts, and weight check-in.</Text>
        <Pressable style={[styles.btn, styles.btnReject]} onPress={doReset} disabled={busy}>
          <Text style={styles.btnText}>Reset sample data</Text>
        </Pressable>
      </View>

      {err && <Text style={styles.err}>{err}</Text>}
      {result && !result.reset && (
        <View style={[styles.card, styles.cardOk]}>
          <Text style={styles.cardTitle}>
            {result.edited ? 'Row updated' : result.deleted ? 'Row deleted' : `Imported ${result.imported} log entr${result.imported === 1 ? 'y' : 'ies'}`}
          </Text>
          {result.accounts_created?.length > 0 && (
            <Text style={styles.sub}>New sources: {result.accounts_created.join(', ')}</Text>
          )}
          {!!result.note && <Text style={styles.note}>{result.note}</Text>}
        </View>
      )}
      {result?.reset && (
        <View style={[styles.card, styles.cardOk]}>
          <Text style={styles.cardTitle}>Reset complete</Text>
          <Text style={styles.sub}>Back to “{result.goal.label}”. Open Dashboard to see it.</Text>
        </View>
      )}
      <Modal visible={!!editing} animationType="slide" transparent onRequestClose={() => setEditing(null)}>
        <View style={styles.modalWrap}>
          <View style={styles.modal}>
            <View style={styles.modalHead}>
              <Text style={styles.h2}>Edit activity</Text>
              <Pressable onPress={() => setEditing(null)}><Text style={styles.close}>x</Text></Pressable>
            </View>
            {editing && (
              <ScrollView>
                <Field label="Date (YYYY-MM-DD)" value={editing.date}
                       onChangeText={(v) => setEditing({ ...editing, date: v })} autoCapitalize="none" />
                <Field label="Amount (kcal)" value={String(editing.amount)}
                       onChangeText={(v) => setEditing({ ...editing, amount: v })} keyboardType="numeric" />
                <Text style={styles.fieldLabel}>Category</Text>
                <View style={styles.segmentRow}>
                  {["meal", "workout"].map((c) => (
                    <Pressable key={c} style={[styles.segment, editing.category === c && styles.segmentOn]}
                               onPress={() => setEditing({ ...editing, category: c })}>
                      <Text style={[styles.segmentText, editing.category === c && styles.segmentTextOn]}>{c}</Text>
                    </Pressable>
                  ))}
                </View>
                <Field label="Source" value={editing.account.name}
                       onChangeText={(v) => setEditing({ ...editing, account: { ...editing.account, name: v } })} />
                <Field label="Description" value={editing.description}
                       onChangeText={(v) => setEditing({ ...editing, description: v })} />
                <GradientBtn label={busy ? "Saving..." : "Save correction"} onPress={saveEdit} disabled={busy} />
              </ScrollView>
            )}
          </View>
        </View>
      </Modal>
    </ScrollView>
  );
}

// The LLM advisor's ranked moves — shown both while held for review and after publish. Each is
// tappable to its receipts (engine_result_id). Numbers come from the engine; the LLM ranked + coached.
function AdviceList({ actions, head, onOpen }) {
  if (!actions?.length) return null;
  return (
    <View style={styles.adviceList}>
      <Text style={styles.adviceHead}>{head}</Text>
      {actions.map((a, i) => (
        <Pressable key={a.id || i} style={styles.advice}
                   onPress={() => a.engine_result_id && onOpen(a.engine_result_id, a.label)}>
          <View style={styles.rankBadge}><Text style={styles.rankText}>{i + 1}</Text></View>
          <View style={{ flex: 1 }}>
            <Text style={styles.adviceLabel}>{a.label}</Text>
            {!!a.why && <Text style={styles.adviceWhy}>{a.why}</Text>}
            {!!a.tip && <Text style={styles.adviceTip}>Try: {a.tip}</Text>}
          </View>
          {typeof a.prob_success === 'number' && (
            <Text style={[styles.fixOdds, { color: oddsColor(a.prob_success) }]}>{pct(a.prob_success)}</Text>
          )}
        </Pressable>
      ))}
    </View>
  );
}

const Center = ({ children }) => <View style={styles.center}>{children}</View>;
const Stat = ({ label, value, color }) => (
  <View style={styles.stat}>
    <Text style={[styles.statVal, color && { color }]}>{value}</Text>
    <Text style={styles.statLbl}>{label}</Text>
  </View>
);

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: C.bg },
  content: { padding: 18, maxWidth: 560, width: '100%', alignSelf: 'center', paddingBottom: 56 },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24, backgroundColor: C.bg },

  nav: { flexDirection: 'row', backgroundColor: '#0a0c20', borderBottomWidth: 1, borderBottomColor: C.cardEdge },
  navTab: { flex: 1, paddingVertical: 15, alignItems: 'center', borderBottomWidth: 2, borderBottomColor: 'transparent' },
  navTabActive: { borderBottomColor: C.violet },
  navTabText: { fontFamily: F.semi, fontSize: 14, color: C.textLo, letterSpacing: 0.3 },
  navTabTextActive: { color: C.textHi },

  eyebrow: { fontFamily: F.bold, fontSize: 11, color: C.violet, letterSpacing: 2, marginBottom: 2 },
  h1: { fontFamily: F.bold, fontSize: 28, color: C.textHi, letterSpacing: -0.5 },
  h2: { fontFamily: F.bold, fontSize: 18, color: C.textHi, marginTop: 22, marginBottom: 8 },
  sub: { fontSize: 13, color: C.textMid, marginTop: 3, lineHeight: 19 },
  sourceLine: { fontSize: 12, color: C.cyan, marginTop: 6, lineHeight: 17 },
  sectionSub: { fontSize: 12, color: C.textLo, marginTop: -2, marginBottom: 4, lineHeight: 17 },

  progressWrap: { height: 10, borderRadius: 6, backgroundColor: C.cardEdge, marginTop: 14, overflow: 'hidden' },
  progressFill: { height: '100%', borderRadius: 6, backgroundColor: C.cyan },
  progressLbl: { fontSize: 12, color: C.textLo, marginTop: 6 },

  momentumCard: { borderRadius: 22, padding: 20, marginTop: 18, overflow: 'hidden' },
  momKicker: { fontFamily: F.bold, fontSize: 11, color: '#e9d5ff', letterSpacing: 1.5, textAlign: 'center' },
  momText: { fontFamily: F.semi, fontSize: 20, color: '#ffffff', marginTop: 12, lineHeight: 29 },
  momLink: { color: '#fde68a', fontWeight: '800', textDecorationLine: 'underline' },
  momNote: { fontSize: 11, color: '#ddd6fe', marginTop: 14, lineHeight: 16 },

  card: {
    backgroundColor: C.card, borderRadius: 18, padding: 18, marginTop: 14,
    borderWidth: 1, borderColor: C.cardEdge,
  },
  cardOk: { borderColor: C.green },
  cardTitle: { fontFamily: F.semi, fontSize: 16, color: C.textHi },
  note: { fontSize: 12, color: C.textMid, marginTop: 10, lineHeight: 17 },
  okMsg: { color: C.green, fontSize: 13, textAlign: 'center', marginTop: 12, lineHeight: 18 },

  field: { marginTop: 12 },
  fieldLabel: { fontFamily: F.semi, color: C.textMid, fontSize: 12, marginTop: 12, marginBottom: 6 },
  fieldInput: {
    borderWidth: 1, borderColor: C.cardEdge, borderRadius: 10, paddingHorizontal: 12,
    paddingVertical: 11, color: C.textHi, backgroundColor: '#0b0e22', fontSize: 14,
  },
  segmentRow: { flexDirection: 'row', gap: 10, marginTop: 12 },
  segmentWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  segment: {
    flex: 1, borderWidth: 1, borderColor: C.cardEdge, borderRadius: 10,
    paddingVertical: 11, alignItems: 'center', backgroundColor: '#0b0e22',
  },
  segmentSmall: {
    borderWidth: 1, borderColor: C.cardEdge, borderRadius: 10,
    paddingVertical: 9, paddingHorizontal: 11, backgroundColor: '#0b0e22',
  },
  segmentOn: { backgroundColor: C.violet, borderColor: C.violet },
  segmentText: { fontFamily: F.semi, color: C.textMid, fontSize: 13 },
  segmentTextOn: { color: '#fff' },

  rowBetween: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  leverPill: {
    fontFamily: F.bold, fontSize: 13, color: C.bg, backgroundColor: C.cyan,
    paddingHorizontal: 12, paddingVertical: 5, borderRadius: 20, overflow: 'hidden',
  },
  estimating: { fontSize: 11, color: C.cyan, marginTop: 8, textAlign: 'center', fontWeight: '600' },

  big: { fontFamily: F.bold, fontSize: 46, letterSpacing: -1, marginVertical: 2 },
  oddsHint: { fontSize: 12, color: C.textLo },
  probTrack: { height: 12, borderRadius: 7, backgroundColor: C.cardEdge, overflow: 'hidden', marginTop: 4, marginBottom: 10 },
  probFill: { height: '100%', borderRadius: 7 },

  statsRow: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 16,
              borderTopWidth: 1, borderTopColor: C.cardEdge, paddingTop: 14 },
  stat: { alignItems: 'center', flex: 1 },
  statVal: { fontFamily: F.bold, fontSize: 18, color: C.textHi },
  statLbl: { fontSize: 11, color: C.textLo, marginTop: 3, letterSpacing: 0.3 },

  fix: {
    backgroundColor: C.card, borderRadius: 14, padding: 15, marginTop: 10,
    flexDirection: 'row', alignItems: 'center', borderWidth: 1, borderColor: C.cardEdge,
  },
  rankBadge: { width: 30, height: 30, borderRadius: 15, backgroundColor: C.violet,
               alignItems: 'center', justifyContent: 'center', marginRight: 13 },
  rankText: { fontFamily: F.bold, color: '#fff', fontSize: 15 },
  fixLabel: { fontFamily: F.semi, fontSize: 15, color: C.textHi },
  fixMeta: { fontSize: 12, color: C.textLo, marginTop: 3 },
  fixRight: { alignItems: 'flex-end', marginLeft: 10 },
  fixOdds: { fontFamily: F.bold, fontSize: 17 },
  fixOddsLbl: { fontSize: 9, color: C.textLo, letterSpacing: 0.3, marginTop: 1 },
  footer: { fontSize: 12, color: C.textLo, marginTop: 16, textAlign: 'center' },
  err: { color: C.rose, fontSize: 14, textAlign: 'center', marginTop: 10 },

  modalWrap: { flex: 1, backgroundColor: 'rgba(0,0,0,0.6)', justifyContent: 'flex-end' },
  modal: {
    backgroundColor: C.card, borderTopLeftRadius: 24, borderTopRightRadius: 24, padding: 18,
    maxHeight: '80%', borderWidth: 1, borderColor: C.cardEdge,
  },
  modalHead: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  close: { fontSize: 20, color: C.textMid, padding: 4 },
  formula: { fontSize: 13, color: C.cyan, fontFamily: 'monospace', marginTop: 10, marginBottom: 4 },
  worked: {
    fontSize: 12.5, color: C.textHi, fontFamily: 'monospace', lineHeight: 20,
    backgroundColor: '#0b0e22', borderRadius: 8, borderWidth: 1, borderColor: C.cardEdge,
    padding: 10, marginBottom: 8,
  },
  txn: { borderTopWidth: 1, borderTopColor: C.cardEdge, paddingVertical: 9 },
  txnMain: { fontSize: 14, color: C.textHi },
  txnSub: { fontSize: 12, color: C.textLo, marginTop: 2 },

  simRow: { flexDirection: 'row', alignItems: 'center', marginTop: 14 },
  checkbox: { width: 22, height: 22, borderRadius: 6, borderWidth: 2, borderColor: C.textLo,
              alignItems: 'center', justifyContent: 'center', marginRight: 10 },
  checkboxOn: { backgroundColor: C.violet, borderColor: C.violet },
  checkMark: { color: '#fff', fontSize: 13, fontWeight: '900' },
  simLabel: { fontSize: 13, color: C.textMid, flex: 1, lineHeight: 18 },

  btn: { backgroundColor: C.violet, borderRadius: 12, paddingVertical: 14, alignItems: 'center', marginTop: 14 },
  btnText: { fontFamily: F.bold, color: '#fff', fontSize: 15 },
  btnApprove: { backgroundColor: C.green, flex: 1 },
  btnReject: { backgroundColor: C.rose, flex: 1 },

  hilBox: { backgroundColor: '#2a2410', borderRadius: 14, padding: 15, marginTop: 14,
            borderWidth: 1, borderColor: C.amber },
  hilTitle: { fontSize: 15, fontWeight: '800', color: C.amber },
  hilMeta: { fontSize: 12, color: '#fcd34d', marginTop: 3 },
  hilDraft: { fontSize: 13, color: C.textMid, fontStyle: 'italic', marginTop: 9, lineHeight: 19 },
  hilBtns: { flexDirection: 'row', gap: 10, marginTop: 12 },

  aiResult: { marginTop: 14, backgroundColor: '#10142f', borderRadius: 14, padding: 15,
              borderWidth: 1, borderColor: C.cardEdge },
  aiCardText: { fontFamily: F.med, fontSize: 17, color: C.textHi, lineHeight: 26 },
  adviceList: { marginTop: 14, borderTopWidth: 1, borderTopColor: C.cardEdge, paddingTop: 12 },
  adviceHead: { fontFamily: F.bold, fontSize: 10, color: C.textLo, letterSpacing: 1, marginBottom: 8 },
  advice: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#181c3d',
            borderRadius: 12, borderWidth: 1, borderColor: C.cardEdge, padding: 12, marginTop: 8 },
  adviceLabel: { fontFamily: F.semi, fontSize: 14, color: C.textHi },
  adviceWhy: { fontSize: 12, color: C.textMid, marginTop: 2, lineHeight: 17 },
  adviceTip: { fontSize: 12, color: C.cyan, marginTop: 6, lineHeight: 17 },
  badge: { fontFamily: F.semi, fontSize: 12, color: C.green, marginTop: 12 },

  csvInput: {
    borderWidth: 1, borderColor: C.cardEdge, borderRadius: 10, padding: 11, marginTop: 10,
    fontFamily: 'monospace', fontSize: 12, minHeight: 120, textAlignVertical: 'top',
    color: C.textHi, backgroundColor: '#0b0e22',
  },
  dataRow: {
    flexDirection: 'row', alignItems: 'center', gap: 8, borderTopWidth: 1,
    borderTopColor: C.cardEdge, paddingVertical: 10, marginTop: 4,
  },
  rowAction: {
    borderWidth: 1, borderColor: C.cardEdge, borderRadius: 8,
    paddingHorizontal: 10, paddingVertical: 7, backgroundColor: '#0b0e22',
  },
  rowActionDanger: { borderColor: C.rose },
  rowActionText: { fontFamily: F.semi, color: C.textHi, fontSize: 12 },
});
