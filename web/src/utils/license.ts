export function formatLicenseBadge(license: string | null | undefined): string {
  if (!license) return 'Open License'
  switch (license) {
    case 'Public domain':
      return 'Public Domain'
    case 'Flickr (license=4)':
      return 'CC BY 2.0'
    case 'Flickr (license=5)':
      return 'CC BY-SA 2.0'
    case 'Flickr (license=9)':
      return 'CC0'
    case 'Flickr (license=10)':
      return 'Public Domain'
    default:
      return license
  }
}

export function sourcePlatformName(sourceUrl: string | null | undefined): string {
  if (!sourceUrl) return 'Source'
  if (sourceUrl.includes('wikimedia.org')) return 'Wikimedia Commons'
  if (sourceUrl.includes('flickr.com')) return 'Flickr'
  return 'Source'
}

export function getPhotoSrc(item: {
  photo_licensed?: boolean
  thumb_url?: string | null
  image_url?: string | null
}): string | null {
  if (item.photo_licensed === false) return null
  return item.thumb_url || item.image_url || null
}
