"""Ballon d'Or Analytics — descriptive decision support for 2025–26.

Run with: streamlit run app.py
The four source CSVs must be beside this file.
"""
from pathlib import Path
import json
import unicodedata

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FILES = {
    'Domestic standard': 'Top5League__25_26_standard.csv',
    'Domestic extra': 'Top5League_25_26_Extra.csv',
    'Champions League standard': 'CL_25_26_standard.csv',
    'Champions League extra': 'CL_25_26_Extra.csv',
}
LEAGUES = ['eng Premier League', 'es La Liga', 'it Serie A', 'de Bundesliga', 'fr Ligue 1']
METRICS = {
    'goals_90': ('Goals / 90', 'Goals × 90 ÷ minutes, including penalties.'),
    'assists_90': ('Assists / 90', 'Assists × 90 ÷ minutes.'),
    'sot_90': ('Shots on target / 90', 'Shots on target × 90 ÷ minutes.'),
    'defense_90': ('Defensive actions / 90', '(Tackles won + interceptions) × 90 ÷ minutes.'),
    'accuracy': ('Shot accuracy (%)', 'Shots on target ÷ shots × 100; undefined when shots = 0.'),
}
PRESETS = {
    'Balanced': [30, 25, 15, 20, 10],
    'Scoring': [50, 15, 20, 5, 10],
    'Playmaking': [15, 55, 10, 15, 5],
    'Defending': [15, 15, 10, 55, 5],
}
COUNTS = ['minutes', 'games', 'goals', 'assists', 'shots', 'shots_on_target',
          'tackles_won', 'interceptions', 'crosses', 'fouls', 'fouled',
          'cards_yellow', 'cards_red']
IDENTITY = ['player', 'birth_year', 'nationality']


def normalize(value):
    """Keep accents, normalize Unicode and spacing, and ignore letter case."""
    return ' '.join(unicodedata.normalize('NFKC', str(value)).casefold().split())


def merge_sources(standard, extra, domestic):
    """Validate a one-to-one source join, retaining standard columns once."""
    keys = ['player', 'team', 'birth_year'] + (['comp_level'] if domestic else [])
    required = set(keys + IDENTITY + ['position', 'minutes', 'games', 'goals', 'assists'])
    for label, frame in [('standard', standard), ('extra', extra)]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f'{label} CSV is missing columns: {", ".join(sorted(missing))}')
        if frame[['player', 'team']].eq('').any().any():
            raise ValueError(f'{label} CSV contains blank player matching fields.')
        if frame.duplicated(keys).any():
            raise ValueError(f'{label} CSV contains duplicate player–team records. Review the source.')
    missing = set(COUNTS) - set(standard.columns) - set(extra.columns)
    if missing:
        raise ValueError('Required performance columns are missing: ' + ', '.join(sorted(missing)))
    joined = standard.merge(extra, on=keys, how='outer', suffixes=('', '_extra'),
                            validate='one_to_one', indicator=True)
    if not joined['_merge'].eq('both').all():
        raise ValueError('Standard and extra CSV records do not fully match. Use the same season and export snapshot.')
    shared = (set(standard.columns) & set(extra.columns)) - set(keys) - {'ranker'}
    for column in shared:
        if not joined[column].eq(joined[column + '_extra']).all():
            raise ValueError(f'Standard and extra CSV values disagree in {column}. Review the exports.')
    joined = joined[list(standard.columns) + [c for c in extra if c not in standard]].copy()
    if domestic and not joined['comp_level'].isin(LEAGUES).all():
        raise ValueError('Domestic input contains leagues outside the five selected competitions.')
    for column in COUNTS:
        joined[column] = pd.to_numeric(joined[column].str.replace(',', '', regex=False), errors='coerce')
    joined['player_id'] = joined[IDENTITY].apply(
        lambda row: json.dumps([normalize(v) for v in row], ensure_ascii=False), axis=1)
    # Distinct written identities collapsing to one normalized identity need manual review.
    distinct = joined[IDENTITY + ['player_id']].drop_duplicates()
    if distinct['player_id'].duplicated().any():
        raise ValueError('Ambiguous normalized player identities were found. Review player names and birth years.')
    return joined


def load_sources():
    frames = {}
    for label, filename in FILES.items():
        path = ROOT / filename
        if not path.is_file():
            raise ValueError(f'Missing {filename}. Place all four CSV files beside app.py.')
        frames[label] = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    domestic = merge_sources(frames['Domestic standard'], frames['Domestic extra'], True)
    champions = merge_sources(frames['Champions League standard'], frames['Champions League extra'], False)
    return domestic, champions, pd.DataFrame([
        {'File': filename, 'Rows': len(frames[label]), 'Columns': len(frames[label].columns)}
        for label, filename in FILES.items()
    ])


def aggregate_players(frame, domestic):
    """Sum transfer spells before computing rates; never average per-90 rates."""
    invalid = (frame[IDENTITY].eq('').any(axis=1) | frame[COUNTS].isna().any(axis=1) | frame[COUNTS].lt(0).any(axis=1)
               | frame[COUNTS].mod(1).ne(0).any(axis=1)
               | frame['shots_on_target'].gt(frame['shots']))
    keeper = frame['position'].str.contains(r'\bGK\b', case=False, regex=True)
    audit = {'Source records': len(frame), 'Invalid identity or count records': int(invalid.sum()),
             'Goalkeeper records': int((keeper & ~invalid).sum())}
    invalid_ids = set(frame.loc[invalid, 'player_id'])
    good = frame.loc[~invalid & ~keeper & ~frame['player_id'].isin(invalid_ids)].copy()
    audit['Other spells excluded for invalid player'] = int((~invalid & ~keeper & frame['player_id'].isin(invalid_ids)).sum())
    agg = {c: 'sum' for c in COUNTS}
    agg.update({c: 'first' for c in IDENTITY})
    for col in ['team', 'position'] + (['comp_level'] if domestic else []):
        agg[col] = lambda values: ' / '.join(sorted(set(values)))
    players = good.groupby('player_id', as_index=False).agg(agg)
    audit['Clean outfield records'] = len(good)
    audit['Unique outfield players'] = len(players)
    audit['Transfer spells consolidated'] = len(good) - len(players)
    minutes = players['minutes'].replace(0, np.nan)
    players['goals_90'] = players['goals'] * 90 / minutes
    players['assists_90'] = players['assists'] * 90 / minutes
    players['sot_90'] = players['shots_on_target'] * 90 / minutes
    players['defense_90'] = (players['tackles_won'] + players['interceptions']) * 90 / minutes
    players['accuracy'] = players['shots_on_target'] / players['shots'].replace(0, np.nan) * 100
    return players, audit


def score_pool(players, minimum, weights):
    active = [m for m, w in zip(METRICS, weights) if w > 0]
    if not active:
        raise ValueError('Set at least one metric weight above zero.')
    normalized = dict(zip(METRICS, np.array(weights, dtype=float) / sum(weights)))
    minutes_ok = players['minutes'].ge(minimum)
    values_ok = pd.Series(np.isfinite(players[active]).all(axis=1), index=players.index)
    cohort = players.loc[minutes_ok & values_ok].copy()
    stats = []
    cohort['score'] = 0.0
    for metric in METRICS:
        values = cohort[metric]
        mean, sd = values.mean(), values.std(ddof=0)
        # Inactive undefined measures stay undefined for display, and contribute zero.
        z = (values - mean) / sd if pd.notna(sd) and sd > 1e-12 else pd.Series(0.0, index=cohort.index)
        cohort['z_' + metric] = z
        contribution = z * normalized[metric] if normalized[metric] else pd.Series(0.0, index=cohort.index)
        cohort['contribution_' + metric] = contribution
        cohort['score'] += contribution
        stats.append({'Metric': METRICS[metric][0], 'Pool mean': mean,
                      'Population SD': sd, 'Effective weight (%)': normalized[metric] * 100})
    audit = {'Below minutes threshold': int((~minutes_ok).sum()),
             'Missing active metric': int((minutes_ok & ~values_ok).sum()),
             'Eligible players': len(cohort)}
    return cohort, pd.DataFrame(stats), audit


def build_model(domestic, champions, minimum, cl_minimum, weights, cl_share):
    scored, stats, eligibility = score_pool(domestic, minimum, weights)
    scored = scored.rename(columns={'score': 'domestic_score'})
    # UCL comparison pool consists only of eligible domestic candidates with UCL records.
    participants = champions.loc[champions['player_id'].isin(scored['player_id'])]
    cl_scores, cl_stats, cl_eligibility = score_pool(participants, cl_minimum, weights)
    cl_columns = ['player_id', 'minutes', 'score'] + [c for c in cl_scores if c.startswith(('z_', 'contribution_'))]
    cl_scores = cl_scores[cl_columns].rename(columns={c: 'cl_' + c for c in cl_columns if c != 'player_id'})
    result = scored.merge(cl_scores, on='player_id', how='left', validate='one_to_one')
    result['cl_eligible'] = result['cl_score'].notna()
    result['cl_score'] = result['cl_score'].fillna(0.0)
    result['cl_minutes'] = result['cl_minutes'].fillna(0)
    result['final_score'] = (1 - cl_share) * result['domestic_score'] + cl_share * result['cl_score']
    result = result.sort_values(['final_score', 'player', 'birth_year', 'nationality'],
                                ascending=[False, True, True, True]).reset_index(drop=True)
    result.insert(0, 'rank', np.arange(1, len(result) + 1))
    return result, stats, cl_stats, eligibility, cl_eligibility


def ranking_comparison(baseline, alternative):
    columns = ['player_id', 'player', 'rank', 'final_score']
    result = baseline[columns].merge(alternative[columns], on='player_id', how='outer', suffixes=('_active', '_scenario'))
    result['Player'] = result['player_active'].fillna(result['player_scenario'])
    result['Rank improvement'] = result['rank_active'] - result['rank_scenario']
    result['Best rank'] = result[['rank_active', 'rank_scenario']].min(axis=1)
    top_a = set(baseline.head(10)['player_id'])
    top_b = set(alternative.head(10)['player_id'])
    overlap = len(top_a & top_b)
    common = result.dropna(subset=['rank_active', 'rank_scenario'])
    correlation = common['rank_active'].corr(common['rank_scenario']) if len(common) >= 2 else np.nan
    return result.sort_values('Best rank'), overlap, correlation


def csv_bytes(frame):
    """Quote CSV fields and escape text that spreadsheet software could execute."""
    import csv
    safe = frame.copy()
    for column in safe.select_dtypes(include=['object', 'string']):
        safe[column] = safe[column].map(lambda value: "'" + value
            if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r', '\n')) else value)
    return safe.to_csv(index=False, quoting=csv.QUOTE_ALL).encode('utf-8-sig')


def main():
    import streamlit as st
    import plotly.express as px

    st.set_page_config(page_title="Ballon d'Or Analytics", page_icon='⚽', layout='wide')
    st.markdown('''<style>
    .stApp {background:#f6f5ef;color:#20372b} h1,h2,h3 {color:#234633}
    [data-testid="stSidebar"] {background:#e7ecdf}
    [data-testid="stMetric"] {background:white;border:1px solid #dce3d7;border-radius:12px;padding:15px}
    </style>''', unsafe_allow_html=True)
    st.title("Ballon d’Or Analytics")
    st.caption('2025–26 • Transparent player comparisons • Descriptive decision support')
    try:
        domestic_raw, champions_raw, inventory = load_sources()
        domestic, domestic_audit = aggregate_players(domestic_raw, True)
        champions, champions_audit = aggregate_players(champions_raw, False)
    except (ValueError, OSError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.info('Deploy app.py, requirements.txt, and the four original CSVs in the same folder.')
        st.stop()

    with st.sidebar:
        st.header('Model controls')
        minimum = st.slider('Minimum domestic minutes', 90, 3000, 900, step=90)
        cl_minimum = st.slider('Minimum Champions League minutes', 90, 900, 270, step=90)
        profile = st.selectbox('Weight profile', list(PRESETS) + ['Custom'])
        weights = PRESETS.get(profile, PRESETS['Balanced']).copy()
        if profile == 'Custom':
            weights = [st.slider(label, 0, 100, value, key=metric)
                       for (metric, (label, _)), value in zip(METRICS.items(), weights)]
        cl_percent = st.slider('Champions League share (%)', 0, 50, 0, step=5)
        cl_share = cl_percent / 100
        st.caption('0% gives the domestic-only semester baseline. Champions League is an optional extension.')
        st.caption('Each slider is relative. Effective metric weights are normalized to total 100%.')
        if sum(weights) == 0:
            st.error('Set at least one metric weight above zero.')
            st.stop()
        st.dataframe(pd.DataFrame({'Metric': [m[0] for m in METRICS.values()],
                     'Share (%)': np.array(weights) / sum(weights) * 100}), hide_index=True)

    result, stats, cl_stats, eligible_audit, cl_audit = build_model(
        domestic, champions, minimum, cl_minimum, weights, cl_share)
    settings = {'season': '2025-26', 'domestic_minimum_minutes': minimum,
                'champions_minimum_minutes': cl_minimum, 'metric_weights': dict(zip(METRICS, weights)),
                'champions_share': cl_share, 'source_files': FILES,
                'transfer_rule': 'Sum spells by normalized name, birth year and nationality',
                'ucl_missing_rule': 'Neutral score zero for nonparticipants or ineligible records'}
    tabs = st.tabs(['Rankings', 'Player comparison', 'Dataset preparation', 'Metric definitions',
                    'Sensitivity checks', 'Validation & project'])

    with tabs[0]:
        st.subheader('Rankings under your chosen criteria')
        cols = st.columns(4)
        cols[0].metric('Eligible domestic players', len(result))
        cols[1].metric('Eligible UCL participants', int(result['cl_eligible'].sum()))
        cols[2].metric('Domestic minutes minimum', minimum)
        cols[3].metric('Champions League share', f'{cl_percent}%')
        if cl_share:
            st.info('UCL scores are standardized within eligible UCL participants in the domestic candidate pool. '
                    'Nonparticipants and below-threshold players receive a neutral UCL score of zero. '
                    'This assumption can benefit or disadvantage players relative to domestic-only results.')
        if result.empty:
            st.warning('No players qualify. Reduce minimum minutes or review active metrics and exclusions.')
        else:
            leader = result.iloc[0]
            st.success(f"Current leader: {leader['player']} · composite score {leader['final_score']:+.3f}")
            col_a, col_b, col_c = st.columns(3)
            search = col_a.text_input('Search player or club')
            selected_leagues = col_b.multiselect('Display leagues', LEAGUES)
            selected_positions = col_c.multiselect('Display positions', ['FW', 'MF', 'DF'])
            filtered = result.copy()
            if search:
                filtered = filtered.loc[filtered['player'].str.contains(search, case=False, regex=False)
                                        | filtered['team'].str.contains(search, case=False, regex=False)]
            if selected_leagues:
                filtered = filtered.loc[filtered['comp_level'].map(lambda v: any(l in v.split(' / ') for l in selected_leagues))]
            if selected_positions:
                filtered = filtered.loc[filtered['position'].map(lambda v: any(p in v.replace(',', ' / ').split(' / ') for p in selected_positions))]
            st.caption('Display filters preserve the full candidate pool and its ranks. Transfer spells are combined per player.')
            shown = ['rank', 'player', 'team', 'comp_level', 'position', 'minutes', 'domestic_score', 'cl_score', 'cl_eligible', 'final_score']
            st.dataframe(filtered[shown].round(3), hide_index=True, width='stretch')
            top = filtered.head(15).iloc[::-1]
            if not top.empty:
                fig = px.bar(top, x='final_score', y='player', orientation='h',
                             labels={'final_score': 'Composite standardized score', 'player': ''},
                             color_discrete_sequence=['#3c674b'], title='Top candidates in this view')
                st.plotly_chart(fig, width='stretch')
            export = result.copy()
            export['domestic_minimum_minutes'] = minimum
            export['cl_minimum_minutes'] = cl_minimum
            export['champions_share'] = cl_share
            for metric, weight in zip(METRICS, weights):
                export['weight_' + metric] = weight / sum(weights)
            st.download_button('Download all rankings and contributions', csv_bytes(export), 'ballon_dor_rankings.csv', 'text/csv')
            st.download_button('Download model settings', json.dumps(settings, indent=2), 'model_settings.json', 'application/json')

    with tabs[1]:
        st.subheader('Compare performance and scoring contributions')
        if len(result) < 2:
            st.info('At least two eligible players are needed for comparison.')
        else:
            indexed = result.set_index('player_id')
            labels = {key: f"{r['player']} · {r['team']} · born {r['birth_year']}" for key, r in indexed.iterrows()}
            picks = st.multiselect('Choose two or three players', list(indexed.index),
                                   default=list(indexed.index[:2]), max_selections=3,
                                   format_func=lambda key: labels[key])
            if picks:
                chosen = indexed.loc[picks]
                raw = chosen[['player', 'minutes'] + list(METRICS)].copy()
                st.caption('Raw metrics below refer to domestic-league performance.')
                st.dataframe(raw.set_index('player').T.rename(index={k: v[0] for k, v in METRICS.items()}).round(3), width='stretch')
                contributions = []
                for _, row in chosen.iterrows():
                    for metric, (label, _) in METRICS.items():
                        contributions.append({'Player': row['player'], 'Metric': label,
                            'Contribution': (1 - cl_share) * row['contribution_' + metric], 'Competition': 'Domestic'})
                        ucl = row.get('cl_contribution_' + metric, np.nan)
                        contributions.append({'Player': row['player'], 'Metric': label,
                            'Contribution': cl_share * (ucl if pd.notna(ucl) else 0), 'Competition': 'Champions League'})
                graph = px.bar(pd.DataFrame(contributions), x='Player', y='Contribution', color='Metric',
                               facet_col='Competition', barmode='relative', title='Contributions to the final score')
                st.plotly_chart(graph, width='stretch')
                st.dataframe(chosen[['player', 'rank', 'domestic_score', 'cl_score', 'cl_eligible', 'final_score']].reset_index(drop=True).round(3), hide_index=True)

    with tabs[2]:
        st.subheader('Source files and cleaning audit')
        st.dataframe(inventory, hide_index=True, width='stretch')
        st.write('Standard and extra exports overlap. The loader verifies matching player–team records and '
                 'agreement on shared values, then adds only the extra columns. Counts are never added across these overlapping files.')
        audit_frame = pd.DataFrame({'Domestic': domestic_audit, 'Champions League': champions_audit}).fillna(0)
        st.dataframe(audit_frame, width='stretch')
        st.dataframe(pd.DataFrame({'Domestic eligibility': eligible_audit, 'UCL eligibility': cl_audit}), width='stretch')
        st.caption('The UCL eligibility audit starts from participants matching the eligible domestic pool.')
        st.write('Missing player identity fields, negative, nonnumeric or fractional counts, and shots on target exceeding shots, are excluded. '
                 'If one spell is invalid, every spell for that player in that competition is excluded. '
                 'Goalkeepers are excluded. Counts across valid transfer spells are summed before computing rates. '
                 'Player matching uses normalized full name, birth year and nationality; club names may differ across competitions.')
        st.warning('Penalties won and conceded are blank throughout the supplied files. These fields are retained in the raw sources and excluded from scoring.')
        st.caption('Shot accuracy remains undefined at zero shots. Players with undefined accuracy are excluded only when its weight is positive. All remaining active measures must be complete.')
        st.dataframe(domestic.head(20), hide_index=True, width='stretch')
        st.download_button('Download prepared domestic players', csv_bytes(domestic), 'prepared_domestic_players.csv', 'text/csv')
        unmatched = champions.loc[~champions['player_id'].isin(domestic['player_id']), ['player', 'team', 'nationality', 'birth_year']]
        with st.expander('UCL players outside the domestic dataset or without an identity match'):
            st.write('Many play outside the top-five leagues. Name variants or transfers outside the observed domestic data may also explain unmatched identities.')
            st.dataframe(unmatched, hide_index=True, width='stretch')
        st.download_button('Download prepared UCL players', csv_bytes(champions), 'prepared_champions_players.csv', 'text/csv')

    with tabs[3]:
        st.subheader('Metrics and scoring method')
        st.dataframe(pd.DataFrame([{'Metric': label, 'Definition': meaning, 'Direction': 'Higher is better'}
                                  for label, meaning in METRICS.values()]), hide_index=True, width='stretch')
        st.latex(r'z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j},\qquad S_i=\sum_j w_j z_{ij}')
        st.write('Each active metric is standardized using the eligible pool mean and population standard deviation. '
                 'A constant metric contributes zero. Effective weights sum to one. Z-scores are recomputed when '
                 'eligibility changes. Domestic and UCL pools are standardized separately.')
        st.latex(r'S_{final,i}=(1-\alpha)S_{domestic,i}+\alpha S_{UCL,i}')
        st.write('The UCL share α defaults to 0 and can rise to 0.50. A UCL score of zero represents the participant-pool mean, '
                 'and is also the chosen neutral value for an unavailable UCL score. Higher scores mean stronger performance '
                 'relative to the selected pool under the chosen criteria. Alphabetical player identity resolves exact score ties.')
        st.subheader('Current domestic reference distribution')
        st.dataframe(stats.round(4), hide_index=True, width='stretch')
        if cl_share:
            st.subheader('Current UCL reference distribution')
            st.dataframe(cl_stats.round(4), hide_index=True, width='stretch')
        st.info('Position-specific adjustments, trophies, international matches, opponent strength, and match importance '
                'are future work. The current common pool can favor certain roles. Goals, shooting volume and accuracy '
                'overlap, so changing their weights can count related performance more than once.')

    with tabs[4]:
        st.subheader('Sensitivity to model assumptions')
        test = st.radio('Scenario to compare', ['Weight profile', 'Domestic minutes', 'Champions League share'], horizontal=True)
        alternative_weights, alternative_minimum, alternative_share = weights, minimum, cl_share
        if test == 'Weight profile':
            alternative_weights = PRESETS[st.selectbox('Alternative profile', list(PRESETS), index=1)]
        elif test == 'Domestic minutes':
            alternative_minimum = st.slider('Alternative domestic minutes', 90, 3000, min(3000, minimum + 360), step=90)
        else:
            alternative_share = st.slider('Alternative UCL share (%)', 0, 50, 25, step=5) / 100
        scenario, _, _, _, _ = build_model(domestic, champions, alternative_minimum,
                                          cl_minimum, alternative_weights, alternative_share)
        movement, overlap, correlation = ranking_comparison(result, scenario)
        if result.empty or scenario.empty:
            st.warning('Both models need eligible players for a meaningful comparison.')
        else:
            a, b, c = st.columns(3)
            a.metric('Shared top-ten players', f'{overlap}/{min(10, len(result), len(scenario))}')
            b.metric('Rank correlation, common players', f'{correlation:.3f}' if pd.notna(correlation) else 'Undefined')
            c.metric('Leader changed', 'Yes' if result.iloc[0]['player_id'] != scenario.iloc[0]['player_id'] else 'No')
            st.write(f"Active leader: **{result.iloc[0]['player']}**. Scenario leader: **{scenario.iloc[0]['player']}**.")
            st.caption('Positive movement means an improved rank. Blank ranks identify players excluded from one scenario. '
                       'Rank correlation is Pearson correlation of ordinal ranks among shared players, equivalent to Spearman '
                       'with the displayed deterministic tie ordering.')
            movement_view = movement[['Player', 'rank_active', 'rank_scenario', 'Rank improvement', 'final_score_active', 'final_score_scenario']]
            st.dataframe(movement_view.head(30).round(3), hide_index=True, width='stretch')
            st.download_button('Download full scenario comparison', csv_bytes(movement_view), 'sensitivity_results.csv', 'text/csv')
            configuration = dict(settings, scenario_type=test, alternative_domestic_minimum=alternative_minimum,
                                 alternative_champions_share=alternative_share,
                                 alternative_weights=dict(zip(METRICS, alternative_weights)))
            st.download_button('Download scenario settings', json.dumps(configuration, indent=2), 'scenario_settings.json', 'application/json')

    with tabs[5]:
        st.subheader('Validation and the PDID framework')
        st.write('**Problem.** Fans and analysts use different criteria when comparing Ballon d’Or candidates. '
                 'The project makes those criteria explicit and tests how assumptions affect candidate rankings.')
        st.write('**Research question.** How does changing the importance of selected performance metrics affect '
                 'the ranking of 2025–26 top-five-league candidates? An extension examines UCL performance.')
        st.write('**Data.** Four supplied FBref CSVs represent standard and extra stats for domestic leagues and UCL. '
                 'The dataset is a fixed user-provided snapshot. The app does not establish its collection date or independently verify the original source.')
        st.write('**Insights.** Compare observed per-90 performance, weighted standardized scores, player contribution charts '
                 'and scenario stability. This is a descriptive weighted decision model. Predictive accuracy is not an evaluation criterion.')
        st.write('**Deployment.** Streamlit runs the application from app.py and the four CSVs. All calculations run on '
                 'the deployed snapshot. Browser interactions update the results and allow CSV exports.')
        checks = []
        def add_check(name, value):
            checks.append({'Check': name, 'Result': 'Pass' if value else 'Review'})
        add_check('One final row per player identity', not result['player_id'].duplicated().any())
        if result.empty:
            checks.append({'Check': 'Score and eligibility checks', 'Result': 'Pending eligible players'})
        else:
            add_check('Domestic minutes threshold', bool(result['minutes'].ge(minimum).all()))
            add_check('Finite final scores', bool(np.isfinite(result['final_score']).all()))
            add_check('Descending score order', bool(result['final_score'].is_monotonic_decreasing))
            reconstructed = sum(result['contribution_' + m] for m in METRICS)
            add_check('Metric contributions reconcile to domestic score', bool(np.allclose(reconstructed, result['domestic_score'])))
            add_check('Competition shares reconcile to final score', bool(np.allclose(
                (1 - cl_share) * result['domestic_score'] + cl_share * result['cl_score'], result['final_score'])))
            for metric, weight in zip(METRICS, weights):
                if not weight:
                    continue
                values = result['z_' + metric]
                sd = result[metric].std(ddof=0)
                expected_variance = 1 if pd.notna(sd) and sd > 1e-12 else 0
                add_check(METRICS[metric][0] + ' standardized mean and variance', bool(
                    np.isclose(values.mean(), 0, atol=1e-8) and np.isclose(np.mean(values ** 2), expected_variance, atol=1e-8)))
        check_frame = pd.DataFrame(checks)
        st.dataframe(check_frame, hide_index=True, width='stretch')
        st.download_button('Download validation checks', csv_bytes(check_frame), 'validation_checks.csv', 'text/csv')
        if not result.empty:
            example = result.iloc[0]
            st.subheader('Trace the leader’s domestic score')
            trace = stats.copy()
            trace['Player raw value'] = [example[m] for m in METRICS]
            trace['Player z-score'] = [example['z_' + m] for m in METRICS]
            trace['Weighted contribution'] = [example['contribution_' + m] for m in METRICS]
            st.dataframe(trace.round(5), hide_index=True, width='stretch')
        st.subheader('Decision value and limitations')
        st.write('A nontechnical user can choose a weight profile, inspect the leading candidates and compare scenarios '
                 'before making an argument or shortlist. The tool makes the tradeoffs reproducible and reduces manual '
                 'spreadsheet work. These benefits have not been measured in a user study.')
        st.write('Transfers are aggregated by name, birth year and nationality. This can require manual review for '
                 'identical identities or spelling differences. League strength and position are not adjusted. '
                 'UCL participation is unequal, and the neutral-score assumption affects comparisons. '
                 'The minutes cutoff reduces exposure to small samples but cannot remove all uncertainty.')
        notes = st.text_area('Record your findings, validation observations and presentation notes', height=150,
                             placeholder='Note your model settings, largest rank changes, and limitations...')
        st.download_button('Download project notes', notes, 'project_notes.txt', 'text/plain')
        st.caption('Notes remain in this browser session while connected. Download them before closing the app.')
        prompt_path = ROOT / 'FINAL_PROMPT.md'
        if prompt_path.exists():
            with st.expander('Final engineered prompt'):
                st.markdown(prompt_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
