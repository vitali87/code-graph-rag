import { Parent as Base, Other } from './lib/types'
import { format } from "catalog-kit"
import { clean } from "platform/labels"
export class Child extends Base {
  override label(): string { return super.label() }
}
export function describe(arg: Child): string {
  return clean(format(arg.label()))
}
export function another(arg: Other): string { return arg.label() }
