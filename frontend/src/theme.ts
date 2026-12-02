export const PALETTE = {
  surface: {
    light: {
      page: '#F3EFE3',
      card: '#FFFFFF',
      border: '#D5CFBD',
      text: '#151A24',
      muted: '#4A5263',
      faint: '#5B6477',
    },
    dark: {
      page: '#14161A',
      card: '#1D2026',
      border: '#343A46',
      text: '#ECE6D4',
      muted: '#B4BBC9',
    },
  },
  accents: {
    slate: '#46536A',
    red: '#E03A3E',
    teal: '#0E9AA7',
    blue: '#2F6FED',
    orange: '#F47A20',
    lime: '#F2B705',
  },
  light: {
    models: {
      'Logistic Regression': '#F2B705',
      SVM: '#2F6FED',
      'Random Forest': '#1E9E63',
      XGBoost: '#F47A20',
    },
    hidden: '#E03A3E',
    normal: '#46536A',
    grid: '#E2E5EA',
    axis: '#647084',
    tooltip: '#FFFFFF',
  },
  dark: {
    models: {
      'Logistic Regression': '#FFC933',
      SVM: '#5B8CFF',
      'Random Forest': '#34C98A',
      XGBoost: '#FF9142',
    },
    hidden: '#FF5A5F',
    normal: '#9AA7BC',
    grid: '#373C46',
    axis: '#AEB8C8',
    tooltip: '#1D2026',
  },
  heat: {
    low: '#E03A3E',
    middle: '#F5B700',
    high: '#1E9E63',
  },
} as const

export function getModelColor(name: string, dark = false): string {
  const colors = dark ? PALETTE.dark.models : PALETTE.light.models
  return colors[name as keyof typeof colors] ?? '#777777'
}

export function textOn(colorHex: string): string {
  if (!/^#[\da-f]{6}$/i.test(colorHex)) return '#171916'

  const channels = [1, 3, 5].map((index) => {
    const channel = Number.parseInt(colorHex.slice(index, index + 2), 16) / 255
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4
  })
  const luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
  const darkContrast = (luminance + 0.05) / 0.05
  const lightContrast = 1.05 / (luminance + 0.05)

  return darkContrast >= lightContrast ? '#171916' : '#FFFFFF'
}

export function heatColor(value0to1: number): string {
  const value = Math.max(0, Math.min(1, value0to1))
  const start = value <= 0.5 ? PALETTE.heat.low : PALETTE.heat.middle
  const end = value <= 0.5 ? PALETTE.heat.middle : PALETTE.heat.high
  const rangeValue = value <= 0.5 ? value * 2 : (value - 0.5) * 2
  const startChannels = [1, 3, 5].map((index) => Number.parseInt(start.slice(index, index + 2), 16))
  const endChannels = [1, 3, 5].map((index) => Number.parseInt(end.slice(index, index + 2), 16))
  const channels = startChannels.map((channel, index) =>
    Math.round(channel + (endChannels[index] - channel) * rangeValue),
  )

  return `#${channels.map((channel) => channel.toString(16).padStart(2, '0')).join('')}`
}
