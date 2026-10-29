// Reference information about the 10-20 system and the 18 bipolar channels of the CHB-MIT montage.
// Shown in the "Channel guide" tab and in the 3-D head tooltips.

export const LETTERS = [
  ["Fp", "Frontopolar", "Over the forehead, just above the eyebrows. Eye blinks and eye movements are strongest here."],
  ["F", "Frontal", "Frontal lobe: planning, behaviour, motor preparation. F7/F8 sit low, over the inferior frontal and anterior temporal region."],
  ["C", "Central", "Over the motor and sensory strips (precentral and postcentral gyri)."],
  ["T", "Temporal", "Over the temporal lobe: memory, language (left), hearing. The most common origin of focal seizures in adults; T7/T8 are the older T3/T4."],
  ["P", "Parietal", "Parietal lobe: sensation and spatial processing. P7/P8 (older T5/T6) cover the posterior temporal region."],
  ["O", "Occipital", "Occipital lobe, at the back of the head: vision. The alpha rhythm (8–13 Hz) is strongest here with eyes closed."],
  ["z", "Midline", "On the line from nose to inion (Fz, Cz, Pz). 'z' stands for zero."],
];

export const NUMBERS = [
  ["Odd numbers (1, 3, 7)", "Left hemisphere"],
  ["Even numbers (2, 4, 8)", "Right hemisphere"],
  ["Small numbers (3, 4)", "Closer to the midline"],
  ["Large numbers (7, 8)", "Further out, towards the ear"],
];

// chain -> human name
export const CHAINS = {
  left_temporal: "Left temporal chain",
  left_parasagittal: "Left parasagittal chain",
  right_parasagittal: "Right parasagittal chain",
  right_temporal: "Right temporal chain",
  midline: "Midline chain",
};

export const CHANNELS = {
  "FP1-F7": ["left_temporal", "Left forehead → left lower frontal / front of the temporal lobe", "Often shows eye-movement artifacts; involved in left anterior temporal seizures."],
  "F7-T7": ["left_temporal", "Front → middle of the left temporal lobe", "A key channel for left temporal-lobe seizures; jaw-muscle (EMG) artifacts are common here."],
  "T7-P7": ["left_temporal", "Middle → back of the left temporal lobe", "Mid/posterior temporal activity; chewing artifacts possible."],
  "P7-O1": ["left_temporal", "Back of the left temporal lobe → left occipital", "Posterior temporal and occipital activity."],
  "FP1-F3": ["left_parasagittal", "Left forehead → left upper frontal lobe", "Frontal activity; eye blinks appear here too."],
  "F3-C3": ["left_parasagittal", "Left frontal → left central (motor strip)", "Frontal and motor-area activity of the left hemisphere."],
  "C3-P3": ["left_parasagittal", "Left central → left parietal", "Sensory-motor and parietal activity; sleep spindles are visible here."],
  "P3-O1": ["left_parasagittal", "Left parietal → left occipital", "Posterior activity; the alpha rhythm shows here."],
  "FP2-F4": ["right_parasagittal", "Right forehead → right upper frontal lobe", "Frontal activity; eye blinks appear here too."],
  "F4-C4": ["right_parasagittal", "Right frontal → right central (motor strip)", "Frontal and motor-area activity of the right hemisphere."],
  "C4-P4": ["right_parasagittal", "Right central → right parietal", "Sensory-motor and parietal activity; sleep spindles are visible here."],
  "P4-O2": ["right_parasagittal", "Right parietal → right occipital", "Posterior activity; the alpha rhythm shows here."],
  "FP2-F8": ["right_temporal", "Right forehead → right lower frontal / front of the temporal lobe", "Often shows eye-movement artifacts; involved in right anterior temporal seizures."],
  "F8-T8": ["right_temporal", "Front → middle of the right temporal lobe", "A key channel for right temporal-lobe seizures; jaw-muscle (EMG) artifacts are common here."],
  "T8-P8": ["right_temporal", "Middle → back of the right temporal lobe", "Mid/posterior temporal activity; chewing artifacts possible."],
  "P8-O2": ["right_temporal", "Back of the right temporal lobe → right occipital", "Posterior temporal and occipital activity."],
  "FZ-CZ": ["midline", "Midline frontal → top of the head (vertex)", "Supplementary motor area; vertex waves of light sleep."],
  "CZ-PZ": ["midline", "Top of the head → midline parietal", "Vertex and midline parietal activity."],
};

export const BIPOLAR_TEXT =
  "Each channel is the voltage DIFFERENCE between two neighbouring electrodes (for example F7 minus T7). " +
  "Activity that is the same under both electrodes cancels out; what remains is local activity between them. " +
  "The 18 channels form five chains running from front to back (the 'double banana'), so a clinician can follow " +
  "where on the head a discharge is strongest. When the same discharge is seen with opposite sign in two " +
  "neighbouring channels of a chain (a phase reversal), its maximum lies under the electrode they share.";
