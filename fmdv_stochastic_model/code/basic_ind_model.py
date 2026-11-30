# load necessary packages
import abc
import collections
from dataclasses import dataclass

import numpy
import pandas
import scipy
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn

import argparse
import json
import sys
import datetime
from pathlib import Path
import os


# Set up classes for data storage
@dataclass
class Buffalo:
    state: str
    age: float

    def age_update(self, time_step):
        self.age += time_step/365.25 # turn daily time step to year to track age

    def __post_init__(self):
        self.age = float(self.age)

class History:
    '''Record simulation history.'''

    def __init__(self):
        self.time = []
        self.state = []

    def update(self, time, herd):
        '''Update for the current `time` and `state`.'''
        self.time.append(time)

        new_states = collections.Counter(
            'carrier' if b.state in {'carrier_1','carrier_2','carrier_3'} else b.state
            for b in herd)

        self.state.append(new_states)

    def to_dataframe(self):
        '''Convert to something more useful.'''
        index = pandas.Index(self.time, name='time')
        df = pandas.DataFrame(self.state, index=index)
        report_states = ['maternal_immunity','susceptible','exposed','infectious','carrier','recovered']
        return df.reindex(columns=report_states).fillna(0).astype(int)


# Set up classes for events

class Event(metaclass=abc.ABCMeta):
    '''Base for a kind of event.'''

    @abc.abstractmethod
    def get_waiting_time(self, rng, herd, buff):
        '''Get a random sample of the waiting time to the next event.'''
        raise NotImplementedError

    @abc.abstractmethod
    def get_state_change(self, rng, herd, index):
        '''Get the change to `state` from this event occurring.'''
        raise NotImplementedError

# Waning event
class Waning(Event):
    '''Waning of 'maternal_immunity' to 'susceptible'.'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['waning_mean_waiting_time']

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'maternal_immunity':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'susceptible'
        return herd

# Birth event
class Birth(Event):
    '''Waning of 'maternal_immunity' to 'susceptible'.'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['birth_mean_waiting_time']

    def get_waiting_time(self, rng, herd, buff):
        if buff.age > 0:
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        if herd[index].state in ['maternal_immunity', 'susceptible', 'exposed', 'infectious']:
            herd.append(Buffalo('susceptible', 0))
        else:
            herd.append(Buffalo('maternal_immunity', 0))
        return herd

# Death event
class Death(Event):
    '''Waning of 'maternal_immunity' to 'susceptible'.'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['death_mean_waiting_time']

    def get_waiting_time(self, rng, herd, buff):
        return rng.exponential(self.mean_waiting_time)

    def get_state_change(self, rng, herd, index):
        del herd[index]
        return herd

# Infection event
class Infection(Event):
    '''Infection of an individual from susceptible class.'''

    def __init__(self, parameters, herd):
        self.beta_acute = parameters['acute_transmission_rate'] / collections.Counter(i.state for i in herd).total()
        self.beta_carrier = parameters['carrier_transmission_rate'] / collections.Counter(i.state for i in herd).total()

    def get_waiting_time(self, rng, herd, buff):

        if buff.state == 'susceptible':
            infectious = collections.Counter(i.state for i in herd)['infectious']
            carriers = collections.Counter(i.state for i in herd)['carrier_1'] + collections.Counter(i.state for i in herd)['carrier_2'] + collections.Counter(i.state for i in herd)['carrier_3'] 
            foi = self.beta_acute * infectious + self.beta_carrier * carriers
            try:
                self.mean_waiting_time = 1 / foi
            except ZeroDivisionError:
                return numpy.inf
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'exposed'
        return herd

# Progression event
class Progression(Event):
    '''Progression of infection from latent to infectious period'.'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['progression_mean_waiting_time']

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'exposed':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'infectious'
        return herd

# Recovery event
class Recovery(Event):
    '''Progression of infection from infectious to carrier or recovered class'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['recovery_mean_waiting_time']
        self.carrier_probability = parameters['carrier_probability']

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'infectious':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = str(rng.choice(['carrier_1', 'recovered'],
                           p=[self.carrier_probability, 1-self.carrier_probability]))
        return herd



# Carrier recover event(s)
class Carrier_Recovery_1(Event):
    '''Progression of infection from infectious to carrier or recovered class'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['carrier_recovery_mean_waiting_time']/3

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'carrier_1':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'carrier_2'
        return herd

class Carrier_Recovery_2(Event):
    '''Progression of infection from infectious to carrier or recovered class'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['carrier_recovery_mean_waiting_time']/3

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'carrier_2':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'carrier_3'
        return herd

class Carrier_Recovery_3(Event):
    '''Progression of infection from infectious to carrier or recovered class'''

    def __init__(self, parameters):
        self.mean_waiting_time = parameters['carrier_recovery_mean_waiting_time']/3

    def get_waiting_time(self, rng, herd, buff):
        if buff.state == 'carrier_3':
            return rng.exponential(self.mean_waiting_time)
        else:
            return numpy.inf

    def get_state_change(self, rng, herd, index):
        herd[index].state = 'recovered'
        return herd



# Creat simulate function

def key_tune(obj):
    return(obj.time)

def simulate(events, time_span, herd_start, seed=None):
    '''Simulate with Gillespie's next-reaction method.
    `events` is a list of all the events that can occur.
    `time_span` is `(time_start, time_end)`.
    `state_start` is the state at `time_start`.
    `seed` is for the random-number generator.'''
    # Simplify by ensuring events is not empty
    assert len(events) > 0
    (time, time_end) = time_span
    # Simplify by ensuring `time_end` is finite
    assert numpy.isfinite(time_end)
    herd = herd_start.copy()
    # Build the random-number generator
    rng = numpy.random.default_rng(seed)
    # Initialize storage of the simulation history
    history = History()
    while True:

        history.update(time, herd)

        if time >= time_end:
            break  # Exit the `while` loop
        if not any(b.state in ('exposed', 'infectious',
                               'carrier_1', 'carrier_2', 'carrier_3') for b in herd):
            break

        herd_event_next = []
        buff_event_next = collections.namedtuple("buff_event_next", ['buff_index','time','event_type'])

        for i in range(len(herd)):
            waiting_times = [
                event.get_waiting_time(rng, herd, herd[i])
                for event in events
                ]
            t_next = min(waiting_times)
            i_next = numpy.argmin(waiting_times)
            next_e = buff_event_next(i, t_next, events[i_next])
            herd_event_next.append(next_e)

        next_event = min(herd_event_next, key = key_tune)
        time_next = time + next_event.time
        if time <= time_end:
            time = time_next
            # Find the position of the minimum in `waiting_times`
            # to find the corresponding event in `events`
            event_next = next_event.event_type
            herd = event_next.get_state_change(rng, herd, next_event.buff_index)

            for i in herd:
                i.age_update(next_event.time)
        else:
            # The next event is after `time_end`
            time = time_end

    return history.to_dataframe()




def run_one(parameters, seed = None):
    '''Initiate herd and run one replicate of the simulation'''
    rng = numpy.random.default_rng(seed)

    n_buff = parameters['n_buff']
    n_inf = parameters['n_inf']
    n_yrs = parameters['n_yrs']
    states = parameters['states']
    p_start = expand_p_start(parameters['p_start'], states)
    p_start = p_start / p_start.sum()   # removes tiny floating-point error

    herd_start = []

    for i in range(n_buff-n_inf):
        buff_state = str(rng.choice(states, p = p_start))
        buff_age = rng.uniform(0,14)
        herd_start.append(Buffalo(buff_state, buff_age))

    for i in range(n_inf):
        herd_start.append(Buffalo('infectious', rng.uniform(0,14)))


  # `events` is a list of (instances) of kinds of `Event()`
    events = (
        Waning(parameters),
        Birth(parameters),
        Death(parameters),
        Infection(parameters, herd_start),
        Progression(parameters),
        Recovery(parameters),
        Carrier_Recovery_1(parameters),
        Carrier_Recovery_2(parameters),
        Carrier_Recovery_3(parameters),
        # etc
    )

    result = simulate(events, (0, 365.25*n_yrs), herd_start, rng)
    return result

# Read in parameters and set them up correctly

required_keys = [
    'birth_mean_waiting_time', 'death_mean_waiting_time', 'waning_mean_waiting_time',
    'acute_transmission_rate', 'carrier_transmission_rate',
    'progression_mean_waiting_time', 'recovery_mean_waiting_time',
    'carrier_probability', 'carrier_recovery_mean_waiting_time',
    'states', 'p_start',
    'seed', 'n_buff', 'n_inf', 'n_yrs', 'n_reps', 'output_file',
]

def load_params(path):
    with open(path) as f:
        params = json.load(f)
    # Fail early on missing keys
    missing = [k for k in required_keys if k not in params]
    if missing:
        raise KeyError(f"parameter file is missing: {missing}")
    # Fail early on bad probabilities
    total = sum(params["p_start"].values())
    if not numpy.isclose(total, 1.0):
        raise ValueError(f"state_probs sum to {total}, not 1")
    return params


def parse_args():
    parser = argparse.ArgumentParser(description="Run the buffalo disease model.")
    parser.add_argument("params", help="path to JSON parameter file")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the seed in the parameter file")
    return parser.parse_args()


carriers = ['carrier_1','carrier_2','carrier_3']

def expand_p_start(p_start, states):
    '''Split the pooled 'carrier' probability equally across the carrier stages
    and return probabilities in the same order as `states`.'''
    p = dict(p_start)
    carrier_total = p.pop('carrier')
    for s in carriers:
        p[s] = carrier_total / len(carriers)
    return numpy.array([p[s] for s in states])


# Set up to run simulations & print outputs
args = parse_args()
parameters = load_params(args.params)
if args.seed is not None:
    parameters['seed'] = args.seed

n_yrs = parameters['n_yrs']
n_reps = parameters['n_reps']
seed = parameters['seed']

rng = numpy.random.default_rng(seed)
rngs = rng.spawn(n_reps)

n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 16)) #Should assign 16, but just in case
reps = joblib.Parallel(n_jobs=n_workers, verbose = 5)(joblib.delayed(run_one)(parameters, rng) for rng in rngs)


# Save and summarize the outputs
out = Path(parameters['output_file'])
out.parent.mkdir(parents=True, exist_ok=True)

# Pickle: saves the list as-is
pandas.to_pickle(reps, f"{out}_reps.pkl")

# Feather: one long table, with the replicate number as a column
combined = pandas.concat(reps, keys=range(n_reps), names=['rep']).reset_index()
combined.to_feather(f"{out}_reps.feather")

# Pull out number of extictions & time to extinctions
# Write the parameters and results into text file

reps_extinct = []
inf_states = ['exposed','infectious','carrier']

for i in range(0,n_reps):
    extinction_day = reps[i].index[-1]
    rep_i = reps[i]
    final_infected = rep_i[inf_states].iloc[-1].sum()

    extinction = bool(final_infected == 0)


    new_row = {'extinction': extinction, 'extinction_day': extinction_day, 'final_infected': final_infected}
    reps_extinct.append(new_row)

reps_extinct = pandas.DataFrame(reps_extinct)

extinct = reps_extinct.query("extinction == True")

n_extinct = len(extinct)
prop_extinct = n_extinct / n_reps
median_day = extinct['extinction_day'].median()   # NaN if no replicate went extinct
mean_day = extinct['extinction_day'].mean()

report_file = f"{out}_report.txt"
with open(report_file, "w") as f:
    f.write("Buffalo disease model run\n")
    f.write(f"Date:    {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
    f.write(f"Command: {' '.join(sys.argv)}\n")
    f.write(f"Seed:    {seed}\n\n")

    f.write("Parameters used\n")
    f.write("---------------\n")
    f.write(json.dumps(parameters, indent=2))
    f.write("\n\n")

    f.write("Extinction summary\n")
    f.write("------------------\n")
    f.write(f"Replicates:                     {n_reps}\n")
    f.write(f"Pathogen went extinct:          {n_extinct} ({prop_extinct:.1%})\n")
    f.write(f"Pathogen persisted:             {n_reps - n_extinct}\n")
    f.write(f"Median extinction time (days): {median_day:.0f}\n")
    f.write(f"Mean extinction time (days):   {mean_day:.0f}\n")


# calculate mean infected individuals each day for all reps (well, every 30 days)

reps_mean_inf = []
n_day = []

for d in range(0, int(365.25*n_yrs), 30):
  n_day = []
  for i in range(0,n_reps):
    row = reps[i].asof(d)
    n = row['infectious'] + row['carrier'] + row['exposed']
    n_day.append(n)

  n_avg = sum(n_day)/len(n_day)
  day_mean = {'day': d, 'avg_infected': n_avg}
  reps_mean_inf.append(day_mean)

reps_mean_inf = pandas.DataFrame(reps_mean_inf)

# Plot # infected individuals over time for each simulation & avg
col = parameters["plot_col"]

fig1, ax1 = plt.subplots(figsize=(10, 3.5))
plt.xlim(0,365.25*n_yrs)

for i in range(0,n_reps):
    reps[i]['total_infected'] = reps[i]['exposed'] + reps[i]['infectious'] + reps[i]['carrier']
    reps[i]['total_infected'].plot(ax=ax1, color = col, alpha = 1, lw = 0.1)

reps_mean_inf.plot(ax=ax1, x = 'day', y = 'avg_infected', color = 'black', lw = 1)
fig1.savefig(f"{out}_num_inf.png", dpi=300, bbox_inches="tight")
plt.close(fig1)

# Plot density plot for extinction time
reps_extinct_true = reps_extinct.query("extinction == True")

fig2, ax2 = plt.subplots(figsize=(10, 2))
plt.xlim(0,365.25*n_yrs)
plt.tick_params(left=False, labelleft=False)

seaborn.kdeplot(data=reps_extinct_true, x="extinction_day",
                cut = 0, color = col, fill = True)

fig2.savefig(f"{out}_ext_yr.png", dpi=300, bbox_inches="tight")
plt.close(fig2)
